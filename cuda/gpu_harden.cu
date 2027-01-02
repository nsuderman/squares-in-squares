// Cycle 46 (Overnight Wave 5): Blackwell sm_120 (RTX 5060 Ti ONLY, GPU 0 guard!)
// GPU Port of third_party/evand_packer/src/harden.rs (Ostashev #575 soft-to-rigid
// momentum re-hardening of Minkowski-rounded unit squares).
//
// Why this replaces gpu_fq_alm.cu for basin jumping:
//   - HOLDS the container side RIGIDLY at L_hold = s0 * hold_f (<= s0!) while
//     softening squares (r: r0 -> 0) and pair stiffness (kp: k0 -> 1.0) over
//     10,000 momentum + decaying-noise steps so entire bands and corners slide
//     past each other and re-crystallize INSIDE the tighter box.
//   - Supports 4 Ostashev modes (global hold-box, tilted hotspot melt, Md
//     diagonal-mirror symmetry subspace, ultra-soft deep compression) AND
//     multi-seed --batch mode for brand-new parametric V-band / 2-strip seeds.
//
// CLI:
//   gpu_harden --test
//   gpu_harden <input.bin> <output.bin>
//   gpu_harden --batch <input.bin> <output.bin>
//   gpu_harden --cavity <input.bin> <output.bin>   (frozen-mold liquefy-and-recrystallize)
//
// Single-seed input header: int32 n, int32 n_reps, int32 n_out, float s0, uint32 seed
// Batch input header:       int32 n, int32 n_seeds, int32 reps_per_seed, int32 n_out, float s0, uint32 seed
// Output binary:            int32 n, int32 kept, then kept * (float s_meas, float max_ov, int32 mode_or_sid, float r0, n*(x,y,th))

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#define MAX_N 1024
#define MAX_PAIRS 6144
#define THREADS 128
#define PI_F 3.14159265358979323846f
#define PI_HALF 1.5707963267948966f
#define PI_QUARTER 0.7853981633974483f
#define SQRT2_F 1.4142135623730951f
#define R_CUT 1.76f
#define SKIN_REBUILD 0.32f

__device__ __constant__ float VS_X[4] = { 1.0f, -1.0f, -1.0f,  1.0f };
__device__ __constant__ float VS_Y[4] = { 1.0f,  1.0f, -1.0f, -1.0f };

__device__ __forceinline__ float sgnf(float v) { return (v >= 0.0f) ? 1.0f : -1.0f; }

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

__device__ __forceinline__ void rho_dev(float d, float &r, float &rp) {
    float s = sinf(d), c = cosf(d);
    r = fabsf(c) + fabsf(s);
    rp = -sgnf(c) * s + sgnf(s) * c;
}

__device__ __forceinline__ float wrap_q_dev(float a) {
    float b = fmodf(a, PI_HALF);
    if (b > PI_QUARTER) b -= PI_HALF;
    if (b <= -PI_QUARTER) b += PI_HALF;
    return b;
}

// Exact GPU port of harden.rs:52-113 (signed distance + gradient wrt [xi, yi, ti, xj, yj, tj]).
__device__ __forceinline__ void sd_grad_dev(
    float xi, float yi, float ti,
    float xj, float yj, float tj,
    float h, bool euclid,
    float &sd_out, float g[6]
) {
    float dx = xj - xi;
    float dy = yj - yi;
    float best = -1e30f;
    float bg0 = 0.0f, bg1 = 0.0f, bg2 = 0.0f, bg3 = 0.0f, bg4 = 0.0f, bg5 = 0.0f;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        bool own_i = (k < 2);
        float phi = (own_i ? ti : tj) + ((k & 1) ? PI_HALF : 0.0f);
        float sp = sinf(phi), cp = cosf(phi);
        float dn = dx * cp + dy * sp;
        float sg = sgnf(dn);
        float tb = own_i ? tj : ti;
        float rb, rbp;
        rho_dev(tb - phi, rb, rbp);
        float gap = sg * dn - h - h * rb;
        if (gap > best) {
            best = gap;
            float dperp = -dx * sp + dy * cp;
            float dphi = sg * dperp + h * rbp;
            float dtb = -h * rbp;
            bg0 = -sg * cp;
            bg1 = -sg * sp;
            bg3 = sg * cp;
            bg4 = sg * sp;
            if (own_i) {
                bg2 = dphi;
                bg5 = dtb;
            } else {
                bg2 = dtb;
                bg5 = dphi;
            }
        }
    }

    if (best <= 0.0f || !euclid) {
        sd_out = best;
        g[0] = bg0; g[1] = bg1; g[2] = bg2;
        g[3] = bg3; g[4] = bg4; g[5] = bg5;
        return;
    }

    // Apart: exact Euclidean distance between core squares of half-side h
    float si = sinf(ti), ci = cosf(ti);
    float sj = sinf(tj), cj = cosf(tj);
    float vix[4], viy[4], vjx[4], vjy[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = VS_X[k], b = VS_Y[k];
        vix[k] = xi + h * (a * ci - b * si);
        viy[k] = yi + h * (a * si + b * ci);
        vjx[k] = xj + h * (a * cj - b * sj);
        vjy[k] = yj + h * (a * sj + b * cj);
    }

    float dbest = 1e30f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f, o4 = 0.0f, o5 = 0.0f;

    #pragma unroll
    for (int side = 0; side < 2; ++side) {
        const float* vax = (side == 0) ? vix : vjx;
        const float* vay = (side == 0) ? viy : vjy;
        const float* vbx = (side == 0) ? vjx : vix;
        const float* vby = (side == 0) ? vjy : viy;
        float cax = (side == 0) ? xi : xj;
        float cay = (side == 0) ? yi : yj;
        float cbx = (side == 0) ? xj : xi;
        float cby = (side == 0) ? yj : yi;

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float px = vax[p], py = vay[p];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int e1 = (e + 1) & 3;
                float ax = vbx[e], ay = vby[e];
                float ex = vbx[e1] - ax;
                float ey = vby[e1] - ay;
                float l2 = ex * ex + ey * ey;
                float t = (l2 > 1e-12f) ? (((px - ax) * ex + (py - ay) * ey) / l2) : 0.0f;
                t = fminf(fmaxf(t, 0.0f), 1.0f);
                float qx = ax + t * ex;
                float qy = ay + t * ey;
                float ux = px - qx;
                float uy = py - qy;
                float d = sqrtf(ux * ux + uy * uy);
                if (d < dbest) {
                    dbest = d;
                    if (d > 1e-12f) {
                        float invd = 1.0f / d;
                        float nx = ux * invd;
                        float ny = uy * invd;
                        float ta = nx * (-(py - cay)) + ny * (px - cax);
                        float tb = -(nx * (-(qy - cby)) + ny * (qx - cbx));
                        if (side == 0) {
                            o0 = nx; o1 = ny; o2 = ta;
                            o3 = -nx; o4 = -ny; o5 = tb;
                        } else {
                            o0 = -nx; o1 = -ny; o2 = tb;
                            o3 = nx; o4 = ny; o5 = ta;
                        }
                    }
                }
            }
        }
    }
    sd_out = dbest;
    g[0] = o0; g[1] = o1; g[2] = o2;
    g[3] = o3; g[4] = o4; g[5] = o5;
}

__device__ __forceinline__ float sat_overlap_dev(
    float xi, float yi, float ti,
    float xj, float yj, float tj
) {
    float dx = xj - xi, dy = yj - yi;
    if (dx * dx + dy * dy >= 2.02f) return -1.0f;
    float si = sinf(ti), ci = cosf(ti);
    float sj = sinf(tj), cj = cosf(tj);
    float cdt = fabsf(cj * ci + sj * si);
    float sdt = fabsf(sj * ci - cj * si);
    float lim = 0.5f * (1.0f + cdt + sdt);
    float o0 = lim - fabsf(dx * ci + dy * si);
    float o1 = lim - fabsf(-dx * si + dy * ci);
    float o2 = lim - fabsf(dx * cj + dy * sj);
    float o3 = lim - fabsf(-dx * sj + dy * cj);
    return fminf(fminf(o0, o1), fminf(o2, o3));
}

__device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
    int* ia = (int*)addr;
    int old = *ia, assumed;
    while (val < __int_as_float(old)) {
        assumed = old;
        old = atomicCAS(ia, assumed, __float_as_int(val));
        if (assumed == old) break;
    }
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* ia = (int*)addr;
    int old = *ia, assumed;
    while (val > __int_as_float(old)) {
        assumed = old;
        old = atomicCAS(ia, assumed, __float_as_int(val));
        if (assumed == old) break;
    }
}

// Self-test kernel verifying sd_grad_dev against central finite differences.
__global__ void self_test_kernel(int n_tests, uint32_t seed, int* out_checked, int* out_bad, float* out_max_err) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_tests) return;
    uint32_t rng = seed ^ (uint32_t)(tid * 2654435761u + 12345u);
    float h = 0.5f - 0.45f * rand_u01(rng);
    float p[6] = {
        0.0f, 0.0f, rand_u01(rng) * 6.283185f,
        (rand_u01(rng) - 0.5f) * 2.2f,
        (rand_u01(rng) - 0.5f) * 2.2f,
        rand_u01(rng) * 6.283185f
    };
    float sd0, g[6];
    sd_grad_dev(p[0], p[1], p[2], p[3], p[4], p[5], h, true, sd0, g);
    if (fabsf(sd0) < 1e-3f) return;

    float eps = 1e-3f;
    float worst = 0.0f;
    bool skip = false;
    for (int k = 0; k < 6; ++k) {
        float pa[6], pb[6];
        for (int j = 0; j < 6; ++j) pa[j] = pb[j] = p[j];
        pa[k] += eps; pb[k] -= eps;
        float sa, sb, ga[6], gb[6];
        sd_grad_dev(pa[0], pa[1], pa[2], pa[3], pa[4], pa[5], h, true, sa, ga);
        sd_grad_dev(pb[0], pb[1], pb[2], pb[3], pb[4], pb[5], h, true, sb, gb);
        if ((sa > 0.0f) != (sb > 0.0f)) { skip = true; break; }
        float fd = (sa - sb) / (2.0f * eps);
        float err = fabsf(fd - g[k]);
        if (err > worst) worst = err;
    }
    if (skip) return;
    atomicAdd(out_checked, 1);
    if (worst > 5e-2f) atomicAdd(out_bad, 1);
    atomicMaxFloat(out_max_err, worst);
}

struct RepState {
    float xref[MAX_N];
    float yref[MAX_N];
    float vx[MAX_N];
    float vy[MAX_N];
    float vth[MAX_N];
    float r_scale[MAX_N];
    float n_scale[MAX_N];
    uint16_t sym_pr[MAX_N];
    uint16_t pair_i[MAX_PAIRS];
    uint16_t pair_j[MAX_PAIRS];
};

__global__ void gpu_harden_kernel(
    int n,
    int n_reps,
    int mode_kind,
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
    float* __restrict__ out_r0,
    int force_sym
) {
    // mode_kind: 0 = single-seed 4-mode, 1 = batch multi-seed, 2 = cavity frozen-mold liquefy
    // force_sym: 0 = default/Md, 2 = C4 quarter-turn pinwheel, 3 = C2 180-deg half-turn
    int batch_mode = (mode_kind == 1);
    int cavity_mode = (mode_kind == 2);
    int rid = blockIdx.x;
    int tid = threadIdx.x;
    RepState* R = &reps[rid];

    __shared__ float sx[MAX_N], sy[MAX_N], sth[MAX_N];
    __shared__ float gx[MAX_N], gy[MAX_N], gth[MAX_N];
    __shared__ float s_L, s_vl, s_gl, s_max_disp;
    __shared__ int s_npairs, s_mode, s_sym, s_base_off, s_mobile_cnt;
    __shared__ float s_r0, s_k0, s_hold_f, s_noise0, s_band, s_mu;
    __shared__ float s_hx1, s_hy1, s_hr1, s_hx2, s_hy2, s_hr2;
    __shared__ float s_min_x, s_max_x, s_min_y, s_max_y, s_max_ov;
    __shared__ int s_cav_wall;
    __shared__ float s_cav_w1, s_cav_w2;

    if (tid == 0) {
        uint32_t rng = seed ^ (uint32_t)(rid * 2654435761u + 1013904223u);
        s_vl = 0.0f;
        s_mu = 0.02f;
        s_sym = 0;
        s_band = 0.0f;
        s_hx1 = s_hy1 = s_hx2 = s_hy2 = -1e9f;
        s_hr1 = s_hr2 = 0.0f;
        s_cav_wall = 0;
        s_cav_w1 = s_cav_w2 = 0.0f;
        s_mobile_cnt = 0;

        if (batch_mode) {
            int sid = (reps_per_seed > 0) ? (rid / reps_per_seed) : 0;
            if (sid >= n_seeds) sid = n_seeds - 1;
            int rsub = (reps_per_seed > 0) ? (rid % reps_per_seed) : 0;
            if (force_sym >= 2) {
                const float r_tab[4] = { 0.16f, 0.24f, 0.32f, 0.40f };
                const float k_tab[2] = { 0.06f, 0.18f };
                const float h_tab[4] = { 0.996f, 0.999f, 1.001f, 1.003f };
                const float n_tab[2] = { 0.008f, 0.018f };
                s_r0 = r_tab[rsub & 3];
                s_k0 = k_tab[(rsub >> 1) & 1];
                s_hold_f = h_tab[(rsub >> 2) & 3];
                s_noise0 = n_tab[rsub & 1];
            } else {
                const float r_tab[4] = { 0.12f, 0.18f, 0.26f, 0.34f };
                const float k_tab[2] = { 0.08f, 0.20f };
                const float h_tab[3] = { 0.995f, 0.999f, 1.001f };
                const float n_tab[2] = { 0.003f, 0.007f };
                s_r0 = r_tab[rsub & 3];
                s_k0 = k_tab[(rsub >> 1) & 1];
                s_hold_f = h_tab[rsub % 3];
                s_noise0 = n_tab[rsub & 1];
            }
            s_mode = sid;
            s_base_off = sid * n;
        } else if (cavity_mode) {
            int cmode = rid & 3;
            s_mode = cmode;
            s_base_off = 0;
            const float r_tab[3] = { 0.20f, 0.28f, 0.36f };
            const float k_tab[3] = { 0.05f, 0.12f, 0.22f };
            const float n_tab[3] = { 0.012f, 0.020f, 0.030f };
            const float h_tab[4] = { 0.996f, 0.9985f, 1.000f, 1.002f };
            s_r0 = r_tab[(rid >> 2) % 3];
            s_k0 = k_tab[(rid >> 3) % 3];
            s_noise0 = n_tab[(rid >> 4) % 3];
            s_hold_f = h_tab[(rid >> 5) & 3];
            s_cav_wall = (rid >> 2) & 3;
            s_cav_w1 = 4.5f + 4.5f * rand_u01(rng);
            s_cav_w2 = 4.0f + 4.0f * rand_u01(rng);
            if (cmode == 2) s_cav_w1 = 4.0f + 4.0f * rand_u01(rng);
            if (cmode == 3) {
                int pick = (int)(xorshift32(rng) % (uint32_t)n);
                for (int tries = 0; tries < 24; ++tries) {
                    int cand = (int)(xorshift32(rng) % (uint32_t)n);
                    if (fabsf(wrap_q_dev(base_th[cand])) > 0.04f) { pick = cand; break; }
                }
                s_hx1 = base_x[pick]; s_hy1 = base_y[pick];
                s_hr1 = 4.5f + 3.5f * rand_u01(rng);
            }
        } else {
            int mode = rid & 3;
            s_mode = mode;
            s_base_off = 0;
            if (mode == 0) {
                // Global hold-box re-harden
                const float r_tab[4] = { 0.16f, 0.22f, 0.28f, 0.36f };
                const float k_tab[3] = { 0.06f, 0.12f, 0.25f };
                const float h_tab[4] = { 0.992f, 0.996f, 0.9985f, 1.000f };
                const float n_tab[3] = { 0.004f, 0.008f, 0.014f };
                s_r0 = r_tab[(rid >> 2) & 3];
                s_k0 = k_tab[(rid >> 2) % 3];
                s_hold_f = h_tab[(rid >> 4) & 3];
                s_noise0 = n_tab[(rid >> 3) % 3];
            } else if (mode == 1) {
                // Hotspot / end-zone localized re-harden (biased near tilted squares!)
                const float r_tab[3] = { 0.22f, 0.32f, 0.40f };
                const float h_tab[3] = { 0.994f, 0.998f, 1.000f };
                s_r0 = r_tab[(rid >> 2) % 3];
                s_k0 = ((rid >> 3) & 1) ? 0.06f : 0.16f;
                s_hold_f = h_tab[(rid >> 4) % 3];
                s_noise0 = ((rid >> 2) & 1) ? 0.016f : 0.008f;
                // Sample a tilted center if possible
                int pick1 = (int)(xorshift32(rng) % (uint32_t)n);
                for (int tries = 0; tries < 24; ++tries) {
                    int cand = (int)(xorshift32(rng) % (uint32_t)n);
                    float a = fabsf(wrap_q_dev(base_th[cand]));
                    if (a > 0.05f) { pick1 = cand; break; }
                }
                int pick2 = (int)(xorshift32(rng) % (uint32_t)n);
                for (int tries = 0; tries < 24; ++tries) {
                    int cand = (int)(xorshift32(rng) % (uint32_t)n);
                    float a = fabsf(wrap_q_dev(base_th[cand]));
                    if (a > 0.05f) { pick2 = cand; break; }
                }
                s_hx1 = base_x[pick1]; s_hy1 = base_y[pick1]; s_hr1 = 4.5f + 3.0f * rand_u01(rng);
                if ((rid >> 2) & 1) {
                    s_hx2 = base_x[pick2]; s_hy2 = base_y[pick2]; s_hr2 = 4.5f + 3.0f * rand_u01(rng);
                }
            } else if (mode == 2) {
                // Symmetric Md subspace re-harden (exact Ostashev #575)
                const float r_tab[3] = { 0.15f, 0.22f, 0.30f };
                const float b_tab[3] = { 0.0f, 1.5f, 3.0f };
                const float h_tab[3] = { 0.994f, 0.998f, 1.000f };
                s_sym = 1;
                s_r0 = r_tab[(rid >> 2) % 3];
                s_k0 = ((rid >> 3) & 1) ? 0.08f : 0.20f;
                s_band = b_tab[(rid >> 4) % 3];
                s_hold_f = h_tab[(rid >> 3) % 3];
                s_noise0 = ((rid >> 2) & 1) ? 0.009f : 0.004f;
            } else {
                // Ultra-soft deep compression
                const float r_tab[3] = { 0.28f, 0.36f, 0.42f };
                const float h_tab[3] = { 0.986f, 0.990f, 0.994f };
                s_r0 = r_tab[(rid >> 2) % 3];
                s_k0 = ((rid >> 3) & 1) ? 0.04f : 0.10f;
                s_hold_f = h_tab[(rid >> 4) % 3];
                s_noise0 = ((rid >> 2) & 1) ? 0.018f : 0.010f;
            }
        }
        s_L = s0 * s_hold_f;
    }
    __syncthreads();

    int boff = s_base_off;
    float hold_f = s_hold_f;
    bool is_hotspot = (!batch_mode && !cavity_mode && s_mode == 1);
    float hx1 = s_hx1, hy1 = s_hy1, hr1_2 = s_hr1 * s_hr1;
    float hx2 = s_hx2, hy2 = s_hy2, hr2_2 = s_hr2 * s_hr2;
    int cav_wall = s_cav_wall;
    float cav_w1 = s_cav_w1, cav_w2 = s_cav_w2;

    for (int i = tid; i < n; i += THREADS) {
        float x = base_x[boff + i] * hold_f;
        float y = base_y[boff + i] * hold_f;
        float t = base_th[boff + i];
        sx[i] = x;
        sy[i] = y;
        sth[i] = t;
        R->vx[i] = R->vy[i] = R->vth[i] = 0.0f;
        if (is_hotspot) {
            float d1 = (x - hx1) * (x - hx1) + (y - hy1) * (y - hy1);
            float d2 = (x - hx2) * (x - hx2) + (y - hy2) * (y - hy2);
            bool in_d = (d1 < hr1_2) || (s_hr2 > 0.0f && d2 < hr2_2);
            R->r_scale[i] = in_d ? 1.0f : 0.15f;
            R->n_scale[i] = in_d ? 1.0f : 0.10f;
        } else if (cavity_mode) {
            bool mob = false;
            float Lc = s0 * hold_f;
            if (s_mode == 0) {
                if (fabsf(wrap_q_dev(t)) > 0.04f) {
                    mob = true;
                } else {
                    float bx = base_x[i], by = base_y[i];
                    for (int j = 0; j < n; ++j) {
                        if (fabsf(wrap_q_dev(base_th[j])) > 0.04f) {
                            float ddx = base_x[j] - bx, ddy = base_y[j] - by;
                            if (ddx * ddx + ddy * ddy < 2.2f * 2.2f) { mob = true; break; }
                        }
                    }
                }
            } else if (s_mode == 1) {
                if (cav_wall == 0) mob = (x <= cav_w1);
                else if (cav_wall == 1) mob = (x >= Lc - cav_w1);
                else if (cav_wall == 2) mob = (y <= cav_w1);
                else mob = (y >= Lc - cav_w1);
            } else if (s_mode == 2) {
                if (cav_wall == 0) mob = (x <= cav_w1) || (y <= cav_w2);
                else if (cav_wall == 1) mob = (x >= Lc - cav_w1) || (y <= cav_w2);
                else if (cav_wall == 2) mob = (x <= cav_w1) || (y >= Lc - cav_w2);
                else mob = (x >= Lc - cav_w1) || (y >= Lc - cav_w2);
            } else {
                float ddx = base_x[i] - hx1, ddy = base_y[i] - hy1;
                mob = (ddx * ddx + ddy * ddy) < hr1_2;
            }
            R->r_scale[i] = mob ? 1.0f : 0.0f;
            R->n_scale[i] = mob ? 1.0f : 0.0f;
            if (mob) atomicAdd(&s_mobile_cnt, 1);
        } else {
            R->r_scale[i] = 1.0f;
            R->n_scale[i] = 1.0f;
        }
    }
    __syncthreads();
    // Guard: if fewer than 12 squares mobile in cavity mode, fall back to wall strip W=7.0
    if (cavity_mode && s_mobile_cnt < 12) {
        float Lc = s0 * hold_f;
        for (int i = tid; i < n; i += THREADS) {
            bool mob = (cav_wall == 0) ? (sx[i] <= 7.0f) :
                       ((cav_wall == 1) ? (sx[i] >= Lc - 7.0f) :
                       ((cav_wall == 2) ? (sy[i] <= 7.0f) : (sy[i] >= Lc - 7.0f)));
            R->r_scale[i] = mob ? 1.0f : 0.0f;
            R->n_scale[i] = mob ? 1.0f : 0.0f;
        }
        __syncthreads();
    }

    // Optional Md diagonal-mirror partner table (matched once at init; skipped for explicit C4/C2 orbits)
    int sym = s_sym;
    float band = s_band;
    if (sym && force_sym < 2) {
        for (int i = tid; i < n; i += THREADS) {
            if (band > 0.0f && fabsf(sx[i] - sy[i]) / SQRT2_F < band) {
                R->sym_pr[i] = 0xFFFFu;
            } else {
                float mx = sy[i], my = sx[i];
                float bd = 1e30f;
                int bp = i;
                for (int j = 0; j < n; ++j) {
                    float ddx = sx[j] - mx, ddy = sy[j] - my;
                    float dd = ddx * ddx + ddy * ddy;
                    if (dd < bd) { bd = dd; bp = j; }
                }
                R->sym_pr[i] = (uint16_t)bp;
            }
        }
        __syncthreads();
    }

    auto sym_project = [&]() {
        if (force_sym == 2) {
            // Exact C4 quarter-turn pinwheel orbit projection around box center c = 0.5 * s_L.
            // Orbit k uses indices k, k+m, k+2m, k+3m (m = n/4); optional center square at 4*m.
            int m = n / 4;
            float c = 0.5f * s_L;
            for (int k = tid; k < m; k += THREADS) {
                int i0 = k, i1 = k + m, i2 = k + 2 * m, i3 = k + 3 * m;
                float dx = 0.25f * ((sx[i0] - c) + (sy[i1] - c) - (sx[i2] - c) - (sy[i3] - c));
                float dy = 0.25f * ((sy[i0] - c) - (sx[i1] - c) - (sy[i2] - c) + (sx[i3] - c));
                sx[i0] = c + dx; sy[i0] = c + dy;
                sx[i1] = c - dy; sy[i1] = c + dx;
                sx[i2] = c - dx; sy[i2] = c - dy;
                sx[i3] = c + dy; sy[i3] = c - dx;

                float vdx = 0.25f * (R->vx[i0] + R->vy[i1] - R->vx[i2] - R->vy[i3]);
                float vdy = 0.25f * (R->vy[i0] - R->vx[i1] - R->vy[i2] + R->vx[i3]);
                R->vx[i0] = vdx;  R->vy[i0] = vdy;
                R->vx[i1] = -vdy; R->vy[i1] = vdx;
                R->vx[i2] = -vdx; R->vy[i2] = -vdy;
                R->vx[i3] = vdy;  R->vy[i3] = -vdx;

                float s4 = sinf(4.0f * sth[i0]) + sinf(4.0f * sth[i1]) + sinf(4.0f * sth[i2]) + sinf(4.0f * sth[i3]);
                float c4 = cosf(4.0f * sth[i0]) + cosf(4.0f * sth[i1]) + cosf(4.0f * sth[i2]) + cosf(4.0f * sth[i3]);
                float th = 0.25f * atan2f(s4, c4);
                sth[i0] = th; sth[i1] = th; sth[i2] = th; sth[i3] = th;

                float vt = 0.25f * (R->vth[i0] + R->vth[i1] + R->vth[i2] + R->vth[i3]);
                R->vth[i0] = vt; R->vth[i1] = vt; R->vth[i2] = vt; R->vth[i3] = vt;
            }
            if ((n & 3) == 1 && tid == 0) {
                int ic = 4 * m;
                sx[ic] = c; sy[ic] = c;
                R->vx[ic] = 0.0f; R->vy[ic] = 0.0f;
            }
            __syncthreads();
            return;
        }
        if (force_sym == 3) {
            // Exact C2 180-deg half-turn orbit projection around box center c = 0.5 * s_L.
            // Orbit k uses indices k, k+m (m = n/2); optional center square at 2*m.
            int m = n / 2;
            float c = 0.5f * s_L;
            for (int k = tid; k < m; k += THREADS) {
                int i0 = k, i1 = k + m;
                float dx = 0.5f * ((sx[i0] - c) - (sx[i1] - c));
                float dy = 0.5f * ((sy[i0] - c) - (sy[i1] - c));
                sx[i0] = c + dx; sy[i0] = c + dy;
                sx[i1] = c - dx; sy[i1] = c - dy;

                float vdx = 0.5f * (R->vx[i0] - R->vx[i1]);
                float vdy = 0.5f * (R->vy[i0] - R->vy[i1]);
                R->vx[i0] = vdx;  R->vy[i0] = vdy;
                R->vx[i1] = -vdx; R->vy[i1] = -vdy;

                float s4 = sinf(4.0f * sth[i0]) + sinf(4.0f * sth[i1]);
                float c4 = cosf(4.0f * sth[i0]) + cosf(4.0f * sth[i1]);
                float th = 0.25f * atan2f(s4, c4);
                sth[i0] = th; sth[i1] = th;

                float vt = 0.5f * (R->vth[i0] + R->vth[i1]);
                R->vth[i0] = vt; R->vth[i1] = vt;
            }
            if ((n & 1) == 1 && tid == 0) {
                int ic = 2 * m;
                sx[ic] = c; sy[ic] = c;
                R->vx[ic] = 0.0f; R->vy[ic] = 0.0f;
            }
            __syncthreads();
            return;
        }
        if (!sym) return;
        for (int i = tid; i < n; i += THREADS) {
            uint16_t j16 = R->sym_pr[i];
            if (j16 == 0xFFFFu) continue;
            int j = (int)j16;
            if (j < i) continue;
            if (j == i) {
                float m = 0.5f * (sx[i] + sy[i]);
                sx[i] = m; sy[i] = m;
                float mv = 0.5f * (R->vx[i] + R->vy[i]);
                R->vx[i] = mv; R->vy[i] = mv;
                float k = roundf(sth[i] / PI_QUARTER);
                sth[i] = k * PI_QUARTER;
                R->vth[i] = 0.0f;
            } else {
                float ax = 0.5f * (sx[i] + sy[j]);
                float bx = 0.5f * (sy[i] + sx[j]);
                sx[i] = ax; sy[i] = bx; sx[j] = bx; sy[j] = ax;
                float av = 0.5f * (R->vx[i] + R->vy[j]);
                float bv = 0.5f * (R->vy[i] + R->vx[j]);
                R->vx[i] = av; R->vy[i] = bv; R->vx[j] = bv; R->vy[j] = av;
                float d = wrap_q_dev(-sth[j] - sth[i]);
                float ti = sth[i] + 0.5f * d;
                sth[i] = ti; sth[j] = -ti;
                float dv = 0.5f * (R->vth[i] - R->vth[j]);
                R->vth[i] = dv; R->vth[j] = -dv;
            }
        }
        __syncthreads();
    };

    auto rebuild_pairs = [&]() {
        if (tid == 0) s_npairs = 0;
        __syncthreads();
        const float r2 = R_CUT * R_CUT;
        for (int i = tid; i < n; i += THREADS) {
            float xi = sx[i], yi = sy[i];
            R->xref[i] = xi;
            R->yref[i] = yi;
            for (int j = i + 1; j < n; ++j) {
                float dx = sx[j] - xi;
                if (fabsf(dx) >= R_CUT) continue;
                float dy = sy[j] - yi;
                if (dx * dx + dy * dy >= r2) continue;
                int pk = atomicAdd(&s_npairs, 1);
                if (pk < MAX_PAIRS) {
                    R->pair_i[pk] = (uint16_t)i;
                    R->pair_j[pk] = (uint16_t)j;
                }
            }
        }
        __syncthreads();
        if (tid == 0 && s_npairs > MAX_PAIRS) s_npairs = MAX_PAIRS;
        __syncthreads();
    };

    auto maybe_rebuild = [&]() {
        if (tid == 0) s_max_disp = 0.0f;
        __syncthreads();
        float ld = 0.0f;
        for (int i = tid; i < n; i += THREADS) {
            float dx = sx[i] - R->xref[i];
            float dy = sy[i] - R->yref[i];
            float d2 = dx * dx + dy * dy;
            if (d2 > ld) ld = d2;
        }
        if (ld > 0.0f) atomicMaxFloat(&s_max_disp, ld);
        __syncthreads();
        if (s_max_disp > (0.5f * SKIN_REBUILD) * (0.5f * SKIN_REBUILD)) {
            rebuild_pairs();
        }
    };

    uint32_t trng = seed ^ (uint32_t)(rid * 1664525u + tid * 1013904223u + 97u);
    const float BETA = 0.85f;
    const float CAP = 0.03f;
    float s_min_clamp = sqrtf((float)n) * 0.98f;
    float s_max_clamp = s0 * 1.05f;

    rebuild_pairs();
    sym_project();

    auto do_step = [&](float r, float kp, float mu, float noise, bool move_l, float lr, bool freeze_mold) {
        maybe_rebuild();
        for (int i = tid; i < n; i += THREADS) {
            gx[i] = gy[i] = gth[i] = 0.0f;
        }
        if (tid == 0) s_gl = 0.0f;
        __syncthreads();

        // Pair penalty energy
        int np = s_npairs;
        for (int pk = tid; pk < np; pk += THREADS) {
            int i = (int)R->pair_i[pk];
            int j = (int)R->pair_j[pk];
            bool mi = !freeze_mold || (R->r_scale[i] > 0.5f);
            bool mj = !freeze_mold || (R->r_scale[j] > 0.5f);
            if (freeze_mold && !mi && !mj) continue;
            float xi = sx[i], yi = sy[i], ti = sth[i];
            float xj = sx[j], yj = sy[j], tj = sth[j];
            float dx = xj - xi, dy = yj - yi;
            if (dx * dx + dy * dy >= 2.0f) continue;
            float rij = is_hotspot ? (r * 0.5f * (R->r_scale[i] + R->r_scale[j])) :
                        (freeze_mold ? (r * 0.5f * (R->r_scale[i] + R->r_scale[j])) : r);
            float hij = 0.5f - rij;
            float sd, gg[6];
            sd_grad_dev(xi, yi, ti, xj, yj, tj, hij, rij > 0.0f, sd, gg);
            float o = 2.0f * rij - sd;
            if (o <= 0.0f) continue;
            float c = -2.0f * kp * o;
            if (mi) {
                atomicAdd(&gx[i], c * gg[0]);
                atomicAdd(&gy[i], c * gg[1]);
                atomicAdd(&gth[i], c * gg[2]);
            }
            if (mj) {
                atomicAdd(&gx[j], c * gg[3]);
                atomicAdd(&gy[j], c * gg[4]);
                atomicAdd(&gth[j], c * gg[5]);
            }
        }

        // Wall penalty energy
        float L = s_L;
        float lgl = 0.0f;
        for (int i = tid; i < n; i += THREADS) {
            if (freeze_mold && R->r_scale[i] < 0.5f) continue;
            float ri = is_hotspot ? (r * R->r_scale[i]) : (freeze_mold ? (r * R->r_scale[i]) : r);
            float hi = 0.5f - ri;
            float rt, rtp;
            rho_dev(sth[i], rt, rtp);
            float w = hi * rt + ri;
            float px = sx[i], py = sy[i];
            float gxi = 0.0f, gyi = 0.0f, gti = 0.0f;

            float q = w - px;
            if (q > 0.0f) { gxi -= 2.0f * q; gti += 2.0f * q * hi * rtp; lgl -= 2.0f * q; }
            q = px + w - L;
            if (q > 0.0f) { gxi += 2.0f * q; gti += 2.0f * q * hi * rtp; lgl -= 2.0f * q; }
            q = w - py;
            if (q > 0.0f) { gyi -= 2.0f * q; gti += 2.0f * q * hi * rtp; lgl -= 2.0f * q; }
            q = py + w - L;
            if (q > 0.0f) { gyi += 2.0f * q; gti += 2.0f * q * hi * rtp; lgl -= 2.0f * q; }

            if (gxi != 0.0f) atomicAdd(&gx[i], gxi);
            if (gyi != 0.0f) atomicAdd(&gy[i], gyi);
            if (gti != 0.0f) atomicAdd(&gth[i], gti);
        }
        if (move_l && lgl != 0.0f) atomicAdd(&s_gl, lgl);
        __syncthreads();

        // Clipped momentum update + decaying Gaussian noise
        for (int i = tid; i < n; i += THREADS) {
            if (freeze_mold && R->r_scale[i] < 0.5f) {
                R->vx[i] = R->vy[i] = R->vth[i] = 0.0f;
                continue;
            }
            float vx = BETA * R->vx[i] - lr * gx[i];
            float vy = BETA * R->vy[i] - lr * gy[i];
            float vt = BETA * R->vth[i] - lr * gth[i];
            float vm = sqrtf(vx * vx + vy * vy);
            if (vm > CAP) { float sc = CAP / vm; vx *= sc; vy *= sc; }
            vt = fminf(fmaxf(vt, -CAP), CAP);
            R->vx[i] = vx; R->vy[i] = vy; R->vth[i] = vt;
            float nx = sx[i] + vx;
            float ny = sy[i] + vy;
            float nt = sth[i] + vt;
            if (noise > 0.0f) {
                float ns = (is_hotspot || freeze_mold) ? (noise * R->n_scale[i]) : noise;
                nx += ns * rand_gauss(trng);
                ny += ns * rand_gauss(trng);
                nt += 1.5f * ns * rand_gauss(trng);
            }
            sx[i] = nx; sy[i] = ny; sth[i] = nt;
        }
        if (tid == 0 && move_l) {
            float g = mu + s_gl;
            float vl = fminf(fmaxf(BETA * s_vl - 0.02f * g, -CAP), CAP);
            float newL = fminf(fmaxf(s_L + vl, s_min_clamp), s_max_clamp);
            s_vl = newL - s_L;
            s_L = newL;
        }
        __syncthreads();
        if (move_l && s_vl != 0.0f) {
            float d = 0.5f * s_vl;
            for (int i = tid; i < n; i += THREADS) {
                sx[i] += d;
                sy[i] += d;
            }
            __syncthreads();
        }
        sym_project();
    };

    float r0 = s_r0, k0 = s_k0, noise0 = s_noise0, mu = s_mu;
    if (cavity_mode) {
        const int PRE = 800;
        const int HOLD_A = 5000;
        const int HOLD_B = 1800;
        const int RELEASE = 2000;
        const int SETTLE = 1500;
        for (int s = 0; s < PRE; ++s) {
            do_step(r0, k0, 0.0f, noise0, false, 0.04f, true);
        }
        // Re-crystallize cavity COMPLETELY (r->0, kp->1, noise->0) while mold is frozen!
        for (int s = 0; s < HOLD_A; ++s) {
            float u = (float)s / (float)HOLD_A;
            float r = r0 * (1.0f - u);
            float kp = powf(k0, 1.0f - u);
            do_step(r, kp, 0.0f, noise0 * (1.0f - u), false, 0.04f, true);
        }
        // Unfreeze mold gently to relax the seam interface
        for (int s = 0; s < HOLD_B; ++s) {
            float u = (float)s / (float)HOLD_B;
            do_step(0.0f, 1.0f, 0.0f, 0.002f * (1.0f - u), false, 0.030f, false);
        }
        for (int s = 0; s < RELEASE; ++s) {
            float u = (float)s / (float)RELEASE;
            do_step(0.0f, 1.0f, mu, 0.001f * (1.0f - u), true, 0.025f, false);
        }
        for (int s = 0; s < SETTLE; ++s) {
            float u = (float)s / (float)SETTLE;
            float m = mu * powf(1e-4f, u);
            do_step(0.0f, 1.0f, m, 0.0f, true, 0.025f, false);
        }
    } else {
        const int PRE = 800;
        const int HOLD = 5500;
        const int RELEASE = 2200;
        const int SETTLE = 1500;
        for (int s = 0; s < PRE; ++s) {
            do_step(r0, k0, 0.0f, noise0, false, 0.04f, false);
        }
        for (int s = 0; s < HOLD; ++s) {
            float u = (float)s / (float)HOLD;
            float r = r0 * (1.0f - u);
            float kp = powf(k0, 1.0f - u);
            do_step(r, kp, 0.0f, noise0 * (1.0f - u), false, 0.04f, false);
        }
        for (int s = 0; s < RELEASE; ++s) {
            float u = (float)s / (float)RELEASE;
            do_step(0.0f, 1.0f, mu, 0.25f * noise0 * (1.0f - u), true, 0.025f, false);
        }
        for (int s = 0; s < SETTLE; ++s) {
            float u = (float)s / (float)SETTLE;
            float m = mu * powf(1e-4f, u);
            do_step(0.0f, 1.0f, m, 0.0f, true, 0.025f, false);
        }
    }

    // Final exact bounding box & SAT max overlap
    rebuild_pairs();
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
        int i = (int)R->pair_i[pk], j = (int)R->pair_j[pk];
        float ov = sat_overlap_dev(sx[i], sy[i], sth[i], sx[j], sy[j], sth[j]);
        if (ov > lmov) lmov = ov;
    }
    atomicMinFloat(&s_min_x, lminx);
    atomicMaxFloat(&s_max_x, lmaxx);
    atomicMinFloat(&s_min_y, lminy);
    atomicMaxFloat(&s_max_y, lmaxy);
    atomicMaxFloat(&s_max_ov, lmov);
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
        out_mode[rid] = s_mode;
        out_r0[rid] = s_r0;
    }
}

int main(int argc, char** argv) {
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

    if (argc >= 2 && strcmp(argv[1], "--test") == 0) {
        int *dchk, *dbad; float *derr;
        int hchk = 0, hbad = 0; float herr = 0.0f;
        cudaMalloc(&dchk, 4); cudaMalloc(&dbad, 4); cudaMalloc(&derr, 4);
        cudaMemcpy(dchk, &hchk, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dbad, &hbad, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(derr, &herr, 4, cudaMemcpyHostToDevice);
        int n_tests = 2000;
        self_test_kernel<<<(n_tests + 127) / 128, 128>>>(n_tests, 46001u, dchk, dbad, derr);
        err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { fprintf(stderr, "test err: %s\n", cudaGetErrorString(err)); return 3; }
        cudaMemcpy(&hchk, dchk, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&hbad, dbad, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&herr, derr, 4, cudaMemcpyDeviceToHost);
        cudaFree(dchk); cudaFree(dbad); cudaFree(derr);
        float frac = (hchk > 0) ? (100.0f * hbad / hchk) : 100.0f;
        printf("GPU_HARDEN SELF-TEST | device='%s' checked=%d bad=%d (%.2f%%) max_err=%.4e\n",
               prop.name, hchk, hbad, frac, herr);
        return (frac <= 2.0f && hchk >= 500) ? 0 : 1;
    }

    int mode_kind = 0;
    int force_sym = 0;
    std::vector<const char*> pos;
    for (int ai = 1; ai < argc; ++ai) {
        if (strcmp(argv[ai], "--batch") == 0) mode_kind = 1;
        else if (strcmp(argv[ai], "--cavity") == 0) mode_kind = 2;
        else if (strcmp(argv[ai], "--sym-c4") == 0) force_sym = 2;
        else if (strcmp(argv[ai], "--sym-c2") == 0) force_sym = 3;
        else pos.push_back(argv[ai]);
    }
    if (pos.size() < 2) {
        fprintf(stderr, "usage: %s --test | [--batch|--cavity] [--sym-c4|--sym-c2] <input.bin> <output.bin>\n", argv[0]);
        return 1;
    }
    const char* in_path = pos[0];
    const char* out_path = pos[1];
    int batch_mode = (mode_kind == 1);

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

    float *dx, *dy, *dth, *dout_x, *dout_y, *dout_th, *dout_s, *dout_ov, *dout_r0;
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
    cudaMalloc(&dout_r0, n_reps * sizeof(float));

    cudaMemcpy(dx, hx.data(), total_in * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dy, hy.data(), total_in * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dth, hth.data(), total_in * sizeof(float), cudaMemcpyHostToDevice);

    if (force_sym == 2 && (n & 3) > 1) {
        fprintf(stderr, "invalid n=%d for --sym-c4 (requires n %% 4 in {0, 1})\n", n);
        fclose(fin); return 1;
    }
    gpu_harden_kernel<<<n_reps, THREADS>>>(
        n, n_reps, mode_kind, n_seeds, reps_per_seed, s0, seed, dx, dy, dth, dreps,
        dout_x, dout_y, dout_th, dout_s, dout_ov, dout_mode, dout_r0, force_sym
    );
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel error: %s\n", cudaGetErrorString(err));
        return 3;
    }

    std::vector<float> ox((size_t)n_reps * n), oy((size_t)n_reps * n), oth((size_t)n_reps * n);
    std::vector<float> os(n_reps), oov(n_reps), or0(n_reps);
    std::vector<int> om(n_reps);
    cudaMemcpy(ox.data(), dout_x, (size_t)n_reps * n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(oy.data(), dout_y, (size_t)n_reps * n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(oth.data(), dout_th, (size_t)n_reps * n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(os.data(), dout_s, n_reps * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(oov.data(), dout_ov, n_reps * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(om.data(), dout_mode, n_reps * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(or0.data(), dout_r0, n_reps * sizeof(float), cudaMemcpyDeviceToHost);

    int n_groups = batch_mode ? n_seeds : 4;
    std::vector<std::vector<int>> by_grp(n_groups);
    for (int r = 0; r < n_reps; ++r) {
        if (std::isfinite(os[r]) && std::isfinite(oov[r]) && os[r] > 0.5f && os[r] < s0 + 0.5f) {
            int g = (om[r] >= 0 && om[r] < n_groups) ? om[r] : 0;
            by_grp[g].push_back(r);
        }
    }
    auto cmp = [&](int a, int b) {
        float ea = os[a] * (1.0f + fmaxf(0.0f, oov[a]));
        float eb = os[b] * (1.0f + fmaxf(0.0f, oov[b]));
        return ea < eb;
    };
    for (int g = 0; g < n_groups; ++g) std::sort(by_grp[g].begin(), by_grp[g].end(), cmp);

    std::vector<int> order;
    if (batch_mode) {
        std::vector<int> g_ord;
        for (int g = 0; g < n_groups; ++g) {
            if (!by_grp[g].empty()) g_ord.push_back(g);
        }
        std::sort(g_ord.begin(), g_ord.end(), [&](int a, int b) { return cmp(by_grp[a][0], by_grp[b][0]); });
        for (int slot = 0; slot < 2 && (int)order.size() < n_out; ++slot) {
            for (int g : g_ord) {
                if (slot < (int)by_grp[g].size() && (int)order.size() < n_out) order.push_back(by_grp[g][slot]);
            }
        }
        for (int slot = 2; slot < reps_per_seed && (int)order.size() < n_out; ++slot) {
            for (int g : g_ord) {
                if (slot < (int)by_grp[g].size() && (int)order.size() < n_out) order.push_back(by_grp[g][slot]);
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
        fwrite(&or0[r], 4, 1, fout);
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
    cudaFree(dout_s); cudaFree(dout_ov); cudaFree(dout_mode); cudaFree(dout_r0);
    return 0;
}
