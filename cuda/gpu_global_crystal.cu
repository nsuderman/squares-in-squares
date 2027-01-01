// Cycle 40 Pillar 2: Blackwell sm_120 (RTX 5060 Ti ONLY, GPU 0 guard!)
// Coherent Multi-Domain Global Crystal Synthesizer.
//
// Replaces polycrystalline random fluid with 6 coherent zero-grain-boundary macro-domain
// families (exact unit-spaced lattices inside each domain, zero fixed (c1, c2) template):
//   0: Diagonal corridor tilted lattice + upright complements (n=229 style)
//   1: Disjoint two-band interior slant + upright background (n=971/232 style)
//   2: Asymmetric two-domain L-wedge (9,4 / 10,4 style)
//   3: 45-degree diamond + upright hybrid (n=230/233/294/406 style)
//   4: V-chevron two-slope trapezoid (Bui/McClenagan style)
//   5: Global rotated lattice + upright wall trim
//
// Uses 4-stage continuous Minkowski rounding (r: 0.30 -> 0.08 -> 0.01 -> 0.0) with FIRE
// damped momentum to melt and optimize ONLY domain seams and corners across 512 replicas/batch.
//
// Input binary (little-endian, 20 bytes):
//   int32 n, int32 n_out, float32 L_tgt, int32 steps, uint32 seed
// Output binary (little-endian):
//   int32 n, int32 kept
//   followed by kept * (float32 max_ov, float32 sum_ov2, int32 seed_fam, float32 q4_val,
//                       n * (float32 x, float32 y, float32 angle_rad))

#include <cuda_runtime.h>
#include <cmath>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

#define MAX_N 512
#define REPS 512
#define THREADS 128
#define MAX_PER_T 4
#define PI_F 3.14159265358979323846f
#define PI_HALF 1.5707963267948966f

__device__ __forceinline__ uint32_t xorshift32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float rand_u01(uint32_t &s) {
    return (float)(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float rand_sym(uint32_t &s) {
    return rand_u01(s) * 2.0f - 1.0f;
}

__device__ __forceinline__ float sgn_f(float x) {
    return (x >= 0.0f) ? 1.0f : -1.0f;
}

__device__ __forceinline__ void pair_sat_force(
    float xi, float yi, float ci, float si,
    float xj, float yj, float cj, float sj,
    float h_eff, float r_round, float stiffness,
    float &fxi, float &fyi, float &tau_i,
    float &ov_out
) {
    float dx = xj - xi;
    float dy = yj - yi;
    if (dx * dx + dy * dy >= 2.04f) {
        fxi = fyi = tau_i = ov_out = 0.0f;
        return;
    }

    float best_sep = -1e9f;
    float bdx = 0.0f, bdy = 0.0f, bti = 0.0f;

    #pragma unroll
    for (int owner = 0; owner < 2; ++owner) {
        float co = owner == 0 ? ci : cj;
        float so = owner == 0 ? si : sj;
        float ct = owner == 0 ? cj : ci;
        float st = owner == 0 ? sj : si;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float ax = (k == 0) ? co : -so;
            float ay = (k == 0) ? so :  co;
            float d_proj = dx * ax + dy * ay;
            float sp = sgn_f(d_proj);
            float ca = ct * ax + st * ay;
            float sa = -st * ax + ct * ay;
            float r_other = h_eff * (fabsf(ca) + fabsf(sa));
            float sep = fabsf(d_proj) - (h_eff + r_other + 2.0f * r_round);
            if (sep >= 0.0f) {
                fxi = fyi = tau_i = ov_out = 0.0f;
                return;
            }
            if (sep > best_sep) {
                best_sep = sep;
                float gdx = sp * ax;
                float gdy = sp * ay;
                float ga = h_eff * (-sgn_f(ca) * sa + sgn_f(sa) * ca);
                float dphi = ga - sp * (-dx * ay + dy * ax);
                bdx = gdx;
                bdy = gdy;
                bti = (owner == 0) ? dphi : -ga;
            }
        }
    }

    float pen = -best_sep;
    ov_out = pen;
    float mag = -stiffness * pen;
    fxi = mag * bdx;
    fyi = mag * bdy;
    tau_i = mag * bti * 0.90f;
}

__device__ __forceinline__ void wall_force(
    float x, float y, float c, float s,
    float L, float h_eff, float r_round, float stiffness,
    float &fx, float &fy, float &tau, float &ov_out
) {
    fx = fy = tau = ov_out = 0.0f;
    float ac = fabsf(c), as = fabsf(s);
    float extent = h_eff * (ac + as) + r_round;
    float d_ext = h_eff * (-sgn_f(c) * s + sgn_f(s) * c);

    float pen_l = extent - x;
    if (pen_l > 0.0f) { fx += stiffness * pen_l; tau -= stiffness * pen_l * d_ext * 0.5f; ov_out = fmaxf(ov_out, pen_l); }
    float pen_r = (x + extent) - L;
    if (pen_r > 0.0f) { fx -= stiffness * pen_r; tau -= stiffness * pen_r * d_ext * 0.5f; ov_out = fmaxf(ov_out, pen_r); }
    float pen_b = extent - y;
    if (pen_b > 0.0f) { fy += stiffness * pen_b; tau -= stiffness * pen_b * d_ext * 0.5f; ov_out = fmaxf(ov_out, pen_b); }
    float pen_t = (y + extent) - L;
    if (pen_t > 0.0f) { fy -= stiffness * pen_t; tau -= stiffness * pen_t * d_ext * 0.5f; ov_out = fmaxf(ov_out, pen_t); }
}

__device__ __forceinline__ void push_sq(
    int &cnt, int n, float *sx, float *sy, float *st_init,
    float x, float y, float a, float L
) {
    if (cnt >= n) return;
    float ext = 0.5f * (fabsf(cosf(a)) + fabsf(sinf(a)));
    if (x < ext - 0.08f || x > L - ext + 0.08f || y < ext - 0.08f || y > L - ext + 0.08f) return;
    sx[cnt] = fminf(fmaxf(x, 0.45f), L - 0.45f);
    sy[cnt] = fminf(fmaxf(y, 0.45f), L - 0.45f);
    st_init[cnt] = a;
    cnt++;
}

// Fast exact-lattice site generator (zero internal overlap inside each coherent domain)
__device__ void init_macro_domain(
    int fam, int n, float L, uint32_t &br,
    float *sx, float *sy, float *st_init
) {
    int cnt = 0;
    const int m = (int)floorf(L);
    const float pitch = 1.001f;
    const float cx = 0.5f * L, cy = 0.5f * L;

    if (fam == 0) {
        // Diagonal corridor: tilted lattice inside |x - y + off| < w_band, upright outside
        float th = (20.0f + 22.0f * rand_u01(br)) * (PI_F / 180.0f);
        if (rand_u01(br) < 0.5f) th = -th;
        float w_band = 2.2f + 3.3f * rand_u01(br);
        float off = (rand_u01(br) - 0.5f) * 2.5f;
        float cs = cosf(th), sn = sinf(th);
        float o1 = rand_u01(br), o2 = rand_u01(br);
        int span = m + 6;
        // First emit upright lattice strictly outside the buffered corridor
        for (int ix = 0; ix < m && cnt < n; ++ix) {
            float x = 0.5f + ix * pitch;
            for (int iy = 0; iy < m && cnt < n; ++iy) {
                float y = 0.5f + iy * pitch;
                if (fabsf(x - y + off) > w_band + 0.55f) {
                    // Anchor far corner to top/bottom walls so upright corners pack tightly
                    float xx = (x - y + off > 0.0f) ? (L - 0.5f - (float)(m - 1 - ix) * pitch) : x;
                    float yy = (x - y + off < 0.0f) ? (L - 0.5f - (float)(m - 1 - iy) * pitch) : y;
                    push_sq(cnt, n, sx, sy, st_init, xx, yy, 0.0f, L);
                }
            }
        }
        // Then emit coherent tilted unit lattice inside the diagonal corridor
        for (int u = -span; u <= span && cnt < n; ++u) {
            for (int v = -span; v <= span && cnt < n; ++v) {
                float lu = (u + o1) * pitch;
                float lv = (v + o2) * pitch;
                float x = cx + lu * cs - lv * sn;
                float y = cy + lu * sn + lv * cs;
                if (fabsf(x - y + off) <= w_band) {
                    push_sq(cnt, n, sx, sy, st_init, x, y, th, L);
                }
            }
        }
    } else if (fam == 1) {
        // Disjoint two-band interior slant (Patch A: top-right horizontal, Patch B: bottom-left vertical)
        float th1 = (20.0f + 14.0f * rand_u01(br)) * (PI_F / 180.0f);
        float th2 = (20.0f + 14.0f * rand_u01(br)) * (PI_F / 180.0f);
        if (rand_u01(br) < 0.5f) th1 = -th1;
        if (rand_u01(br) < 0.5f) th2 = -th2;
        float h1 = 0.28f * L + 0.16f * L * rand_u01(br);
        float w2 = 0.28f * L + 0.16f * L * rand_u01(br);
        float y_cut = L - h1;
        float x_cut = w2;
        // Upright squares in complementary quadrants (bottom-right & middle-left)
        for (int ix = 0; ix < m && cnt < n; ++ix) {
            for (int iy = 0; iy < m && cnt < n; ++iy) {
                float x = 0.5f + ix * pitch;
                float y = 0.5f + iy * pitch;
                int in_a = (y > y_cut - 0.35f && x > 0.35f * L);
                int in_b = (x < x_cut + 0.35f && y < 0.65f * L);
                if (!in_a && !in_b) {
                    float xx = (x > 0.5f * L) ? (L - 0.5f - (float)(m - 1 - ix) * pitch) : x;
                    float yy = (y > 0.5f * L) ? (L - 0.5f - (float)(m - 1 - iy) * pitch) : y;
                    push_sq(cnt, n, sx, sy, st_init, xx, yy, 0.0f, L);
                }
            }
        }
        float c1 = cosf(th1), s1 = sinf(th1);
        float c2 = cosf(th2), s2 = sinf(th2);
        int span = m + 4;
        for (int u = -span; u <= span && cnt < n; ++u) {
            for (int v = -span; v <= span && cnt < n; ++v) {
                float x = 0.68f * L + u * pitch * c1 - v * pitch * s1;
                float y = (L - 0.5f * h1) + u * pitch * s1 + v * pitch * c1;
                if (y >= y_cut + 0.1f && x >= 0.35f * L + 0.1f) {
                    push_sq(cnt, n, sx, sy, st_init, x, y, th1, L);
                }
            }
        }
        for (int u = -span; u <= span && cnt < n; ++u) {
            for (int v = -span; v <= span && cnt < n; ++v) {
                float x = 0.5f * w2 + u * pitch * c2 - v * pitch * s2;
                float y = 0.32f * L + u * pitch * s2 + v * pitch * c2;
                if (x <= x_cut - 0.1f && y <= 0.65f * L - 0.1f) {
                    push_sq(cnt, n, sx, sy, st_init, x, y, th2, L);
                }
            }
        }
    } else if (fam == 2) {
        // Asymmetric two-domain L-wedge (upright core + top strip + right strip)
        float frac_a = 0.56f + 0.22f * rand_u01(br);
        float frac_b = 0.56f + 0.22f * rand_u01(br);
        int a = (int)floorf(frac_a * L);
        int b = (int)floorf(frac_b * L);
        if (a < 4) a = 4; if (b < 4) b = 4;
        float th1 = (16.0f + 20.0f * rand_u01(br)) * (PI_F / 180.0f);
        float th2 = (16.0f + 20.0f * rand_u01(br)) * (PI_F / 180.0f);
        for (int ix = 0; ix < a && cnt < n; ++ix) {
            for (int iy = 0; iy < b && cnt < n; ++iy) {
                push_sq(cnt, n, sx, sy, st_init, 0.5f + ix * pitch, 0.5f + iy * pitch, 0.0f, L);
            }
        }
        float c1 = cosf(th1), s1 = sinf(th1);
        float c2 = cosf(th2), s2 = sinf(th2);
        int span = m + 4;
        for (int u = -span; u <= span && cnt < n; ++u) {
            for (int v = -span; v <= span && cnt < n; ++v) {
                float x = 0.5f * L + u * pitch * c1 - v * pitch * s1;
                float y = 0.5f * (b + L) + u * pitch * s1 + v * pitch * c1;
                if (y >= (float)b + 0.45f) {
                    push_sq(cnt, n, sx, sy, st_init, x, y, -th1, L);
                }
            }
        }
        for (int u = -span; u <= span && cnt < n; ++u) {
            for (int v = -span; v <= span && cnt < n; ++v) {
                float x = 0.5f * (a + L) + u * pitch * c2 - v * pitch * s2;
                float y = 0.5f * b + u * pitch * s2 + v * pitch * c2;
                if (x >= (float)a + 0.45f && y < (float)b + 0.25f) {
                    push_sq(cnt, n, sx, sy, st_init, x, y, th2, L);
                }
            }
        }
    } else if (fam == 3) {
        // 45-degree diamond + upright hybrid (diagonal half-plane split)
        float cut = (0.72f + 0.65f * rand_u01(br)) * L;
        int mode_diag = (int)(xorshift32(br) & 1u);
        for (int ix = 0; ix < m && cnt < n; ++ix) {
            for (int iy = 0; iy < m && cnt < n; ++iy) {
                float x = 0.5f + ix * pitch;
                float y = 0.5f + iy * pitch;
                float dval = mode_diag ? (x + y) : (x + 0.3f * y);
                if (dval < cut - 0.55f) {
                    push_sq(cnt, n, sx, sy, st_init, x, y, 0.0f, L);
                }
            }
        }
        const float inv_s2 = 0.70710678f * pitch;
        int span = m + 8;
        float ph = rand_u01(br);
        for (int u = -span; u <= span && cnt < n; ++u) {
            for (int v = -span; v <= span && cnt < n; ++v) {
                float x = cx + (u - v + ph) * inv_s2;
                float y = cy + (u + v + ph) * inv_s2;
                float dval = mode_diag ? (x + y) : (x + 0.3f * y);
                if (dval >= cut + 0.25f) {
                    push_sq(cnt, n, sx, sy, st_init, x, y, 0.78539816f, L);
                }
            }
        }
    } else if (fam == 4) {
        // V-chevron two-slope trapezoid (Bui/McClenagan style)
        float th = (16.0f + 18.0f * rand_u01(br)) * (PI_F / 180.0f);
        float y_band = (0.48f + 0.24f * rand_u01(br)) * L;
        int b = (int)floorf(y_band);
        if (b < 4) b = 4;
        for (int ix = 0; ix < m && cnt < n; ++ix) {
            for (int iy = 0; iy < b && cnt < n; ++iy) {
                push_sq(cnt, n, sx, sy, st_init, 0.5f + ix * pitch, 0.5f + iy * pitch, 0.0f, L);
            }
        }
        float cs = cosf(th), sn = sinf(th);
        int span = m + 4;
        float x_mid = (0.40f + 0.20f * rand_u01(br)) * L;
        for (int u = -span; u <= span && cnt < n; ++u) {
            for (int v = -span; v <= span && cnt < n; ++v) {
                float x = 0.5f * x_mid + u * pitch * cs - v * pitch * sn;
                float y = 0.5f * (b + L) + u * pitch * sn + v * pitch * cs;
                if (y >= (float)b + 0.45f && x < x_mid - 0.1f) {
                    push_sq(cnt, n, sx, sy, st_init, x, y, th, L);
                }
            }
        }
        for (int u = -span; u <= span && cnt < n; ++u) {
            for (int v = -span; v <= span && cnt < n; ++v) {
                float x = 0.5f * (x_mid + L) + u * pitch * cs + v * pitch * sn;
                float y = 0.5f * (b + L) - u * pitch * sn + v * pitch * cs;
                if (y >= (float)b + 0.45f && x >= x_mid + 0.1f) {
                    push_sq(cnt, n, sx, sy, st_init, x, y, -th, L);
                }
            }
        }
    } else {
        // Global rotated lattice + upright wall trim
        float th = (8.0f + 37.0f * rand_u01(br)) * (PI_F / 180.0f);
        float cs = cosf(th), sn = sinf(th);
        float o1 = rand_u01(br), o2 = rand_u01(br);
        int span = m + 6;
        for (int u = -span; u <= span && cnt < n; ++u) {
            for (int v = -span; v <= span && cnt < n; ++v) {
                float x = cx + (u + o1) * pitch * cs - (v + o2) * pitch * sn;
                float y = cy + (u + o1) * pitch * sn + (v + o2) * pitch * cs;
                push_sq(cnt, n, sx, sy, st_init, x, y, th, L);
            }
        }
    }

    // Place any remaining squares randomly with small tilt (mostly along seams / upper-right)
    while (cnt < n) {
        sx[cnt] = 0.55f + rand_u01(br) * (L - 1.1f);
        sy[cnt] = 0.55f + rand_u01(br) * (L - 1.1f);
        st_init[cnt] = rand_u01(br) * PI_HALF;
        cnt++;
    }
}

__global__ void global_crystal_kernel(
    int n, float L, int steps, uint32_t base_seed,
    float *out_coords, float *out_max_ov, float *out_sum_ov2, int *out_fam, float *out_q4
) {
    __shared__ float sx[MAX_N];
    __shared__ float sy[MAX_N];
    __shared__ float st_init[MAX_N];
    __shared__ float sc[MAX_N];
    __shared__ float ss[MAX_N];
    __shared__ float red_p[THREADS];
    __shared__ float red_f[THREADS];
    __shared__ float red_q[THREADS];
    __shared__ float s_dt;

    const int rep = blockIdx.x;
    const int tid = threadIdx.x;
    const int fam = rep % 6;

    uint32_t rng = base_seed ^ (uint32_t)(rep * 2654435761u) ^ (uint32_t)((tid + 1) * 2246822519u);
    if (rng == 0u) rng = 0x9e3779b9u;
    xorshift32(rng);

    if (tid == 0) {
        uint32_t br = base_seed ^ (uint32_t)(rep * 1597334677u) | 1u;
        xorshift32(br);
        init_macro_domain(fam, n, L, br, sx, sy, st_init);
        s_dt = 0.010f;
    }
    __syncthreads();

    float lx[MAX_PER_T], ly[MAX_PER_T], lt[MAX_PER_T];
    float vx[MAX_PER_T], vy[MAX_PER_T], vt[MAX_PER_T];
    float fx[MAX_PER_T], fy[MAX_PER_T], ft[MAX_PER_T];
    int mcnt = 0;

    for (int i = tid; i < n; i += THREADS) {
        float px = sx[i], py = sy[i], pt = st_init[i];
        float cc, ss0;
        __sincosf(pt, &ss0, &cc);
        sc[i] = cc; ss[i] = ss0;
        lx[mcnt] = px; ly[mcnt] = py; lt[mcnt] = pt;
        vx[mcnt] = 0.0f; vy[mcnt] = 0.0f; vt[mcnt] = 0.0f;
        fx[mcnt] = 0.0f; fy[mcnt] = 0.0f; ft[mcnt] = 0.0f;
        mcnt++;
    }
    __syncthreads();

    float alpha_fire = 0.12f;
    int pos_streak = 0;
    const float inv_n = 1.0f / (float)n;

    for (int step = 0; step < steps; ++step) {
        float frac = (float)step / (float)steps;
        float r_round, stiff, shake;
        if (frac < 0.20f) {
            r_round = 0.30f;
            stiff = 0.9f;
            shake = 0.004f;
        } else if (frac < 0.55f) {
            float u = (frac - 0.20f) / 0.35f;
            r_round = 0.30f + (0.08f - 0.30f) * u;
            stiff = 1.05f;
            shake = 0.001f * (1.0f - u);
        } else if (frac < 0.80f) {
            float u = (frac - 0.55f) / 0.25f;
            r_round = 0.08f + (0.01f - 0.08f) * u;
            stiff = 1.2f;
            shake = 0.0f;
        } else {
            r_round = 0.0f;
            stiff = 1.4f;
            shake = 0.0f;
        }
        float h_eff = 0.5f - r_round;

        float p_loc = 0.0f, f2_loc = 0.0f;
        float dt = s_dt;

        for (int m = 0; m < mcnt; ++m) {
            int i = tid + m * THREADS;
            float xi = lx[m], yi = ly[m], ci = sc[i], si = ss[i];
            float fxi = 0.0f, fyi = 0.0f, tau_i = 0.0f, ovw = 0.0f;
            wall_force(xi, yi, ci, si, L, h_eff, r_round, stiff * 1.4f, fxi, fyi, tau_i, ovw);
            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                float dfx, dfy, dtau, ovp;
                pair_sat_force(xi, yi, ci, si, sx[j], sy[j], sc[j], ss[j], h_eff, r_round, stiff, dfx, dfy, dtau, ovp);
                fxi += dfx; fyi += dfy; tau_i += dtau;
            }
            fx[m] = fxi; fy[m] = fyi; ft[m] = tau_i;
            p_loc += vx[m] * fxi + vy[m] * fyi + vt[m] * tau_i;
            f2_loc += fxi * fxi + fyi * fyi + tau_i * tau_i;
        }

        red_p[tid] = p_loc;
        red_f[tid] = f2_loc;
        __syncthreads();
        for (int s = THREADS / 2; s > 0; s >>= 1) {
            if (tid < s) {
                red_p[tid] += red_p[tid + s];
                red_f[tid] += red_f[tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            float P = red_p[0];
            if (P > 0.0f) {
                pos_streak++;
                if (pos_streak > 5) {
                    s_dt = fminf(s_dt * 1.06f, 0.028f);
                    alpha_fire *= 0.99f;
                }
            } else {
                pos_streak = 0;
                s_dt = fmaxf(s_dt * 0.55f, 0.002f);
                alpha_fire = 0.12f;
            }
            dt = s_dt;
        }
        __syncthreads();

        float Ptot = red_p[0];
        float vnorm = 0.0f;
        if (Ptot > 0.0f) {
            float vn_loc = 0.0f;
            for (int m = 0; m < mcnt; ++m) vn_loc += vx[m]*vx[m] + vy[m]*vy[m] + vt[m]*vt[m];
            red_q[tid] = vn_loc;
            __syncthreads();
            for (int s = THREADS / 2; s > 0; s >>= 1) {
                if (tid < s) red_q[tid] += red_q[tid + s];
                __syncthreads();
            }
            vnorm = sqrtf(red_q[0]);
        } else {
            __syncthreads();
        }
        float fnorm = sqrtf(red_f[0] + 1e-18f);
        float blend = (Ptot > 0.0f && fnorm > 1e-9f) ? (alpha_fire * vnorm / fnorm) : 0.0f;
        float keep = (Ptot > 0.0f) ? (1.0f - alpha_fire) : 0.0f;

        for (int m = 0; m < mcnt; ++m) {
            int i = tid + m * THREADS;
            vx[m] = keep * vx[m] + blend * fx[m] + dt * fx[m];
            vy[m] = keep * vy[m] + blend * fy[m] + dt * fy[m];
            vt[m] = keep * vt[m] + blend * ft[m] + dt * ft[m];
            float dx = fminf(fmaxf(dt * vx[m] + (shake > 0.0f ? shake * rand_sym(rng) : 0.0f), -0.15f), 0.15f);
            float dy = fminf(fmaxf(dt * vy[m] + (shake > 0.0f ? shake * rand_sym(rng) : 0.0f), -0.15f), 0.15f);
            float da = fminf(fmaxf(dt * vt[m] + (shake > 0.0f ? shake * 1.2f * rand_sym(rng) : 0.0f), -0.15f), 0.15f);
            lx[m] = fminf(fmaxf(lx[m] + dx, 0.25f), L - 0.25f);
            ly[m] = fminf(fmaxf(ly[m] + dy, 0.25f), L - 0.25f);
            lt[m] += da;
            sx[i] = lx[m]; sy[i] = ly[m];
            float cc, ss0;
            __sincosf(lt[m], &ss0, &cc);
            sc[i] = cc; ss[i] = ss0;
        }
        __syncthreads();
    }

    float max_loc = 0.0f, sum2_loc = 0.0f, q_loc = 0.0f;
    for (int m = 0; m < mcnt; ++m) {
        int i = tid + m * THREADS;
        float xi = lx[m], yi = ly[m], ci = sc[i], si = ss[i];
        float fx0, fy0, t0, ovw;
        wall_force(xi, yi, ci, si, L, 0.5f, 0.0f, 1.0f, fx0, fy0, t0, ovw);
        if (ovw > max_loc) max_loc = ovw;
        sum2_loc += ovw * ovw;
        for (int j = i + 1; j < n; ++j) {
            float dfx, dfy, dtau, ovp;
            pair_sat_force(xi, yi, ci, si, sx[j], sy[j], sc[j], ss[j], 0.5f, 0.0f, 1.0f, dfx, dfy, dtau, ovp);
            if (ovp > max_loc) max_loc = ovp;
            sum2_loc += ovp * ovp;
        }
        q_loc += cosf(4.0f * lt[m]);
        int base = (rep * n + i) * 3;
        out_coords[base + 0] = xi;
        out_coords[base + 1] = yi;
        out_coords[base + 2] = lt[m];
    }
    red_p[tid] = max_loc;
    red_f[tid] = sum2_loc;
    red_q[tid] = q_loc;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            red_p[tid] = fmaxf(red_p[tid], red_p[tid + s]);
            red_f[tid] += red_f[tid + s];
            red_q[tid] += red_q[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_max_ov[rep] = red_p[0];
        out_sum_ov2[rep] = red_f[0];
        out_fam[rep] = fam;
        out_q4[rep] = red_q[0] * inv_n;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in.bin> <out.bin>\n", argv[0]);
        return 2;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        fprintf(stderr, "ABORT: cudaSetDevice(0) failed\n");
        return 3;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || strstr(prop.name, "5060") == NULL) {
        fprintf(stderr, "ABORT: GPU 0 is '%s', expected RTX 5060!\n", prop.name);
        return 3;
    }

    FILE *fin = fopen(argv[1], "rb");
    if (!fin) { perror("open in"); return 2; }
    int32_t n = 0, n_out = 0, steps = 0;
    float L_tgt = 0.0f;
    uint32_t seed = 0;
    if (fread(&n, 4, 1, fin) != 1 || fread(&n_out, 4, 1, fin) != 1 ||
        fread(&L_tgt, 4, 1, fin) != 1 || fread(&steps, 4, 1, fin) != 1 ||
        fread(&seed, 4, 1, fin) != 1) {
        fprintf(stderr, "Bad input header\n");
        fclose(fin);
        return 2;
    }
    fclose(fin);
    if (n <= 0 || n > MAX_N || L_tgt <= 1.0f || steps <= 0) {
        fprintf(stderr, "Invalid params: n=%d L=%.3f steps=%d\n", n, L_tgt, steps);
        return 2;
    }
    if (n_out <= 0 || n_out > REPS) n_out = 16;

    size_t coord_bytes = (size_t)REPS * (size_t)n * 3 * sizeof(float);
    float *d_coords = nullptr, *d_max = nullptr, *d_sum = nullptr, *d_q4 = nullptr;
    int *d_fam = nullptr;
    cudaMalloc(&d_coords, coord_bytes);
    cudaMalloc(&d_max, REPS * sizeof(float));
    cudaMalloc(&d_sum, REPS * sizeof(float));
    cudaMalloc(&d_fam, REPS * sizeof(int));
    cudaMalloc(&d_q4, REPS * sizeof(float));

    auto t0 = std::chrono::steady_clock::now();
    global_crystal_kernel<<<REPS, THREADS>>>(n, L_tgt, steps, seed, d_coords, d_max, d_sum, d_fam, d_q4);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA kernel error: %s\n", cudaGetErrorString(err));
        return 4;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    float *h_coords = (float *)malloc(coord_bytes);
    float *h_max = (float *)malloc(REPS * sizeof(float));
    float *h_sum = (float *)malloc(REPS * sizeof(float));
    int *h_fam = (int *)malloc(REPS * sizeof(int));
    float *h_q4 = (float *)malloc(REPS * sizeof(float));
    cudaMemcpy(h_coords, d_coords, coord_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_max, d_max, REPS * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sum, d_sum, REPS * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fam, d_fam, REPS * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_q4, d_q4, REPS * sizeof(float), cudaMemcpyDeviceToHost);

    float fam_best[6] = {99.f, 99.f, 99.f, 99.f, 99.f, 99.f};
    float min_ov_tilt = 99.f;
    int near_cnt = 0;
    int order[REPS];
    for (int r = 0; r < REPS; ++r) {
        order[r] = r;
        int fm = h_fam[r];
        if (fm >= 0 && fm < 6 && h_max[r] < fam_best[fm]) fam_best[fm] = h_max[r];
        if (h_q4[r] < 0.78f && h_max[r] < min_ov_tilt) min_ov_tilt = h_max[r];
        if (h_max[r] < 0.035f) near_cnt++;
    }
    for (int i = 1; i < REPS; ++i) {
        int key = order[i];
        int j = i - 1;
        while (j >= 0 && (h_max[order[j]] > h_max[key] ||
               (h_max[order[j]] == h_max[key] && h_sum[order[j]] > h_sum[key]))) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = key;
    }

    // Split output: first half strictly non-upright tilted crystals (q4 < 0.78), rest best overall
    int sel[REPS];
    int used[REPS];
    memset(used, 0, sizeof(used));
    int half = n_out / 2;
    int sel_cnt = 0;
    for (int i = 0; i < REPS && sel_cnt < half; ++i) {
        int r = order[i];
        if (h_q4[r] < 0.78f) {
            sel[sel_cnt++] = r;
            used[r] = 1;
        }
    }
    for (int i = 0; i < REPS && sel_cnt < n_out; ++i) {
        int r = order[i];
        if (!used[r]) {
            sel[sel_cnt++] = r;
            used[r] = 1;
        }
    }

    FILE *fout = fopen(argv[2], "wb");
    if (!fout) { perror("open out"); return 2; }
    int32_t out_n = n, kept = sel_cnt;
    fwrite(&out_n, 4, 1, fout);
    fwrite(&kept, 4, 1, fout);
    for (int k = 0; k < kept; ++k) {
        int r = sel[k];
        fwrite(&h_max[r], 4, 1, fout);
        fwrite(&h_sum[r], 4, 1, fout);
        fwrite(&h_fam[r], 4, 1, fout);
        fwrite(&h_q4[r], 4, 1, fout);
        fwrite(&h_coords[(size_t)r * n * 3], 4, (size_t)n * 3, fout);
    }
    fclose(fout);

    printf("{\"gpu\": \"%s\", \"n\": %d, \"reps\": %d, \"min_ov\": %.6f, \"min_ov_tilt\": %.6f, \"near_cnt\": %d, "
           "\"fam_best\": [%.5f, %.5f, %.5f, %.5f, %.5f, %.5f], \"sec\": %.4f, \"reps_per_s\": %.1f}\n",
           prop.name, n, REPS, h_max[order[0]], min_ov_tilt, near_cnt,
           fam_best[0], fam_best[1], fam_best[2], fam_best[3], fam_best[4], fam_best[5],
           sec, (double)REPS / (sec > 1e-6 ? sec : 1e-6));

    free(h_coords); free(h_max); free(h_sum); free(h_fam); free(h_q4);
    cudaFree(d_coords); cudaFree(d_max); cudaFree(d_sum); cudaFree(d_fam); cudaFree(d_q4);
    return 0;
}
