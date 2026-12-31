// Blackwell sm_120 (RTX 5060 Ti) Fluid-to-Crystal Lubachevsky-Stillinger global annealer.
// Safety rule: ALWAYS pins to GPU 0 and aborts if device 0 is not an RTX 5060.
//
// Input binary format (seeds.bin):
//   int32 batch_size, int32 n, int32 s1_grow, int32 s2_quench, int32 num_hops, float T_init, float s_start
//   For each item b in [0, batch_size):
//     float L_init, float L_min
//     float x[n], y[n], theta[n], pin_w[n]
//
// Output binary format (out.bin):
//   For each item b in [0, batch_size):
//     float L_final, float max_ov
//     float x[n], y[n], theta[n]

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

#define MAX_N 1024
#define BLOCK_SIZE 256
#define MAX_OWN 4

__device__ __forceinline__ float sgnf(float x) {
    return (x >= 0.0f) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float sgnf_soft(float x) {
    if (x > 1e-4f) return 1.0f;
    if (x < -1e-4f) return -1.0f;
    return x * 1e4f;
}

__device__ __forceinline__ uint32_t rng_step(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float rng_uni(uint32_t &s) {
    return (float)(rng_step(s) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float rng_sym(uint32_t &s) {
    return rng_uni(s) * 2.0f - 1.0f;
}

__device__ float block_reduce_sum(float val, float* red) {
    int tid = threadIdx.x;
    red[tid] = val;
    __syncthreads();
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    float res = red[0];
    __syncthreads();
    return res;
}

__device__ float block_reduce_max(float val, float* red) {
    int tid = threadIdx.x;
    red[tid] = isfinite(val) ? val : 1e20f;
    __syncthreads();
    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    float res = red[0];
    __syncthreads();
    return res;
}

__device__ void compute_forces(
    int n,
    float eff_side,
    float half_l,
    float k_pair,
    float k_wall,
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ st,
    const float* __restrict__ sc,
    const float* __restrict__ ss,
    float fx[MAX_OWN],
    float fy[MAX_OWN],
    float ft[MAX_OWN],
    float &local_max_ov,
    float &local_max_wv,
    int &local_bad
) {
    const float h = 0.5f * eff_side;
    const float hw = 0.5f * fminf(eff_side, 1.0f);
    const float max_d2 = eff_side * eff_side * 2.04f;
    local_max_ov = 0.0f;
    local_max_wv = 0.0f;
    local_bad = 0;

    int tid = threadIdx.x;
    for (int m = 0; m < MAX_OWN; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i >= n) break;

        float xi = sx[i];
        float yi = sy[i];
        float ti = st[i];
        float ci = sc[i];
        float si = ss[i];
        if (!isfinite(xi) || !isfinite(yi) || !isfinite(ti)) {
            local_bad = 1;
            fx[m] = fy[m] = ft[m] = 0.0f;
            continue;
        }

        float afx = 0.0f;
        float afy = 0.0f;
        float aft = 0.0f;

        // 1. Box wall forces inside [-half_l, +half_l]^2
        float r = hw * (fabsf(ci) + fabsf(si));
        float dr_dt = hw * (-sgnf_soft(ci) * si + sgnf_soft(si) * ci);

        float v0 = r - xi - half_l;
        if (v0 > 0.0f) { afx += k_wall * v0; aft -= k_wall * v0 * dr_dt; local_max_wv = fmaxf(local_max_wv, v0); }
        float v1 = xi + r - half_l;
        if (v1 > 0.0f) { afx -= k_wall * v1; aft -= k_wall * v1 * dr_dt; local_max_wv = fmaxf(local_max_wv, v1); }
        float v2 = r - yi - half_l;
        if (v2 > 0.0f) { afy += k_wall * v2; aft -= k_wall * v2 * dr_dt; local_max_wv = fmaxf(local_max_wv, v2); }
        float v3 = yi + r - half_l;
        if (v3 > 0.0f) { afy -= k_wall * v3; aft -= k_wall * v3 * dr_dt; local_max_wv = fmaxf(local_max_wv, v3); }

        // 2. Pairwise exact hard-min SAT forces
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float dx = sx[j] - xi;
            float dy = sy[j] - yi;
            float d2 = dx * dx + dy * dy;
            if (d2 >= max_d2) continue;

            float cj = sc[j];
            float sj = ss[j];
            float cdt = cj * ci + sj * si;
            float sdt = sj * ci - cj * si;
            float limit = h * (1.0f + fabsf(cdt) + fabsf(sdt));

            float p0 = dx * ci + dy * si;
            float p1 = -dx * si + dy * ci;
            float p2 = dx * cj + dy * sj;
            float p3 = -dx * sj + dy * cj;

            float o0 = limit - fabsf(p0);
            if (o0 <= 0.0f) continue;
            float o1 = limit - fabsf(p1);
            if (o1 <= 0.0f) continue;
            float o2 = limit - fabsf(p2);
            if (o2 <= 0.0f) continue;
            float o3 = limit - fabsf(p3);
            if (o3 <= 0.0f) continue;

            float d = o0;
            int k_best = 0;
            if (o1 < d) { d = o1; k_best = 1; }
            if (o2 < d) { d = o2; k_best = 2; }
            if (o3 < d) { d = o3; k_best = 3; }

            local_max_ov = fmaxf(local_max_ov, d);
            float scale = -k_pair * d;
            float dlim_dt = h * (sgnf_soft(cdt) * sdt - sgnf_soft(sdt) * cdt);

            if (k_best == 0) {
                float s = sgnf(p0);
                afx += scale * (s * ci);
                afy += scale * (s * si);
                aft += scale * (dlim_dt - s * (-dx * si + dy * ci));
            } else if (k_best == 1) {
                float s = sgnf(p1);
                afx += scale * (-s * si);
                afy += scale * (s * ci);
                aft += scale * (dlim_dt - s * (-dx * ci - dy * si));
            } else if (k_best == 2) {
                float s = sgnf(p2);
                afx += scale * (s * cj);
                afy += scale * (s * sj);
                aft += scale * dlim_dt;
            } else {
                float s = sgnf(p3);
                afx += scale * (-s * sj);
                afy += scale * (s * cj);
                aft += scale * dlim_dt;
            }
        }

        afx = fminf(fmaxf(afx, -25.0f), 25.0f);
        afy = fminf(fmaxf(afy, -25.0f), 25.0f);
        aft = fminf(fmaxf(aft, -20.0f), 20.0f);
        fx[m] = afx;
        fy[m] = afy;
        ft[m] = aft;
    }
}

__device__ float measure_block_L(
    int n,
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ sc,
    const float* __restrict__ ss,
    float* red,
    int &any_bad
) {
    int tid = threadIdx.x;
    float l_min_x = 1e30f, l_max_x = -1e30f, l_min_y = 1e30f, l_max_y = -1e30f;
    int bad = 0;
    for (int m = 0; m < MAX_OWN; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i >= n) break;
        if (!isfinite(sx[i]) || !isfinite(sy[i]) || !isfinite(sc[i]) || !isfinite(ss[i])) {
            bad = 1;
            continue;
        }
        float r = 0.5f * (fabsf(sc[i]) + fabsf(ss[i]));
        l_min_x = fminf(l_min_x, sx[i] - r);
        l_max_x = fmaxf(l_max_x, sx[i] + r);
        l_min_y = fminf(l_min_y, sy[i] - r);
        l_max_y = fmaxf(l_max_y, sy[i] + r);
    }
    any_bad = (block_reduce_max((float)bad, red) > 0.5f) ? 1 : 0;
    if (any_bad) return 1e30f;
    float b_min_x = -block_reduce_max(-l_min_x, red);
    float b_max_x = block_reduce_max(l_max_x, red);
    float b_min_y = -block_reduce_max(-l_min_y, red);
    float b_max_y = block_reduce_max(l_max_y, red);
    float lm = fmaxf(b_max_x - b_min_x, b_max_y - b_min_y);
    return isfinite(lm) ? lm : 1e30f;
}

__global__ void gpu_fluid_kernel(
    int batch_size,
    int n,
    int s1_grow,
    int s2_quench,
    int num_hops,
    float T_init,
    float s_start,
    const float* __restrict__ in_L_init,
    const float* __restrict__ in_L_min,
    const float* __restrict__ in_x,
    const float* __restrict__ in_y,
    const float* __restrict__ in_t,
    float* __restrict__ out_L_final,
    float* __restrict__ out_max_ov,
    float* __restrict__ out_x,
    float* __restrict__ out_y,
    float* __restrict__ out_t
) {
    int b = blockIdx.x;
    if (b >= batch_size) return;

    __shared__ float sx[MAX_N];
    __shared__ float sy[MAX_N];
    __shared__ float st[MAX_N];
    __shared__ float sc[MAX_N];
    __shared__ float ss[MAX_N];
    __shared__ float red[BLOCK_SIZE];
    __shared__ float s_L;
    __shared__ float s_dt;
    __shared__ float s_alpha;
    __shared__ int s_npos;
    __shared__ float s_step_l;
    __shared__ int s_bad;
    __shared__ float s_best_L;
    __shared__ float s_best_ov;
    __shared__ int s_save_best;
    __shared__ float s_hop_cx, s_hop_cy, s_hop_r, s_hop_sx, s_hop_sy, s_hop_dt;
    __shared__ int s_hop_kind;

    int tid = threadIdx.x;
    size_t base = (size_t)b * (size_t)n;
    const float area_lb = sqrtf((float)n) - 1e-3f;
    const float L_init = in_L_init[b];
    const float L_min = in_L_min[b];
    const float L_breath_cap = L_init + 0.25f;

    float vx[MAX_OWN], vy[MAX_OWN], vt[MAX_OWN];
    float fx[MAX_OWN], fy[MAX_OWN], ft[MAX_OWN];

    for (int m = 0; m < MAX_OWN; ++m) {
        int i = tid + m * BLOCK_SIZE;
        vx[m] = vy[m] = vt[m] = 0.0f;
        fx[m] = fy[m] = ft[m] = 0.0f;
        if (i < n) {
            sx[i] = in_x[base + i];
            sy[i] = in_y[base + i];
            st[i] = in_t[base + i];
            __sincosf(st[i], &ss[i], &sc[i]);
        }
    }

    if (tid == 0) {
        s_L = L_init;
        s_dt = 0.015f;
        s_alpha = 0.12f;
        s_npos = 0;
        s_step_l = 0.015f;
        s_bad = 0;
        s_best_L = 1e30f;
        s_best_ov = 1e30f;
        s_save_best = 0;
    }
    __syncthreads();

    uint32_t rng = 0x9E3779B9u ^ ((uint32_t)b * 2654435761u) ^ ((uint32_t)tid * 1597334677u);
    float local_ov = 0.0f;
    int hops = (num_hops < 1) ? 1 : num_hops;

    for (int hop = 0; hop < hops; ++hop) {
        // Odd hops perform a 1200-step warm Langevin Re-Melt from eff_side=0.90!
        bool is_remelt = (hop > 0) && ((hop % 2) == 1);
        int cur_s1 = (hop == 0) ? s1_grow : (is_remelt ? 1200 : 0);
        int cur_s2 = (hop == 0) ? s2_quench : 2400;
        int total_steps = cur_s1 + cur_s2;
        float cur_s_start = (hop == 0) ? s_start : 0.90f;
        float cur_T = (hop == 0) ? T_init : 0.018f;

        if (hop > 0) {
            if (s_best_ov > 1e-4f || s_bad) break;
            for (int m = 0; m < MAX_OWN; ++m) {
                int i = tid + m * BLOCK_SIZE;
                vx[m] = vy[m] = vt[m] = 0.0f;
                if (i < n) {
                    sx[i] = out_x[base + i];
                    sy[i] = out_y[base + i];
                    st[i] = out_t[base + i];
                    __sincosf(st[i], &ss[i], &sc[i]);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int seed_i = (int)(rng_step(rng) % (uint32_t)n);
                s_hop_cx = sx[seed_i];
                s_hop_cy = sy[seed_i];
                s_hop_r = 2.2f + 2.6f * rng_uni(rng);
                s_hop_sx = 0.14f * rng_sym(rng);
                s_hop_sy = 0.14f * rng_sym(rng);
                s_hop_dt = 0.09f * rng_sym(rng);
                s_hop_kind = hop % 3;
                s_L = s_best_L + (is_remelt ? (0.005f + 0.03f * rng_uni(rng)) : (0.008f + 0.04f * rng_uni(rng)));
                s_dt = 0.015f;
                s_alpha = 0.10f;
                s_npos = 0;
                s_step_l = 0.015f;
            }
            __syncthreads();
            float r2 = s_hop_r * s_hop_r;
            for (int m = 0; m < MAX_OWN; ++m) {
                int i = tid + m * BLOCK_SIZE;
                if (i >= n) break;
                if (s_hop_kind == 0) {
                    float dx = sx[i] - s_hop_cx;
                    float dy = sy[i] - s_hop_cy;
                    if (dx * dx + dy * dy <= r2) {
                        sx[i] += s_hop_sx + 0.02f * rng_sym(rng);
                        sy[i] += s_hop_sy + 0.02f * rng_sym(rng);
                        st[i] += s_hop_dt + 0.04f * rng_sym(rng);
                    }
                } else if (s_hop_kind == 1) {
                    if (fabsf(st[i]) > 0.05f) {
                        st[i] += 0.6f * s_hop_dt;
                        sx[i] += 0.015f * rng_sym(rng);
                        sy[i] += 0.015f * rng_sym(rng);
                    }
                } else {
                    if (fabsf(sy[i] - s_hop_cy) < s_hop_r) {
                        sx[i] += s_hop_sx;
                        st[i] += 0.5f * s_hop_dt;
                    }
                }
                if (st[i] > 0.785398f) st[i] -= 1.5707963f;
                if (st[i] < -0.785398f) st[i] += 1.5707963f;
                __sincosf(st[i], &ss[i], &sc[i]);
            }
            __syncthreads();
        }

        float local_wv = 0.0f;
        local_ov = 0.0f;
        int local_bad = 0;
        float init_side = (cur_s1 > 0) ? cur_s_start : 1.00010f;
        float init_kp = (cur_s1 > 0) ? 2.0f : 14.0f;
        float init_kw = (cur_s1 > 0) ? 6.0f : 24.0f;
        compute_forces(n, init_side, 0.5f * s_L, init_kp, init_kw,
                       sx, sy, st, sc, ss, fx, fy, ft, local_ov, local_wv, local_bad);
        if (local_bad) s_bad = 1;
        __syncthreads();
        if (s_bad) break;

        for (int step = 0; step < total_steps; ++step) {
            bool in_s1 = (step < cur_s1);
            float t = in_s1 ? ((float)step / (float)cur_s1) : 1.0f;
            float grow = 1.0f - (1.0f - t) * (1.0f - t);
            float eff_side = in_s1 ? (cur_s_start + (1.00010f - cur_s_start) * grow) : 1.00010f;
            float k_pair = in_s1 ? (2.0f + 12.0f * grow) : 14.0f;
            float k_wall = in_s1 ? (6.0f + 18.0f * grow) : 24.0f;
            float temp = (in_s1 && cur_T > 0.0f) ? (cur_T * (1.0f - t) * (1.0f - t)) : 0.0f;

            if (step == cur_s1 && cur_s1 > 0) {
                for (int m = 0; m < MAX_OWN; ++m) { vx[m] = vy[m] = vt[m] = 0.0f; }
                if (tid == 0) {
                    s_dt = 0.015f;
                    s_alpha = 0.10f;
                    s_npos = 0;
                    s_step_l = 0.015f;
                }
                __syncthreads();
                compute_forces(n, 1.00010f, 0.5f * s_L, 14.0f, 24.0f,
                               sx, sy, st, sc, ss, fx, fy, ft, local_ov, local_wv, local_bad);
                if (local_bad) s_bad = 1;
                __syncthreads();
                if (s_bad) break;
            }

            if (in_s1) {
                // Stage 1: Pure damped Langevin MD (NO FIRE P<=0 brakes!)
                const float dt = 0.030f;
                const float damp = 0.88f + 0.06f * grow;
                int my_bad = 0;
                for (int m = 0; m < MAX_OWN; ++m) {
                    int i = tid + m * BLOCK_SIZE;
                    if (i >= n) break;
                    vx[m] = damp * vx[m] + fx[m] * dt + temp * rng_sym(rng);
                    vy[m] = damp * vy[m] + fy[m] * dt + temp * rng_sym(rng);
                    vt[m] = damp * vt[m] + ft[m] * dt * 0.8f + temp * 0.8f * rng_sym(rng);

                    const float max_v = 2.5f;
                    if (fabsf(vx[m]) > max_v) vx[m] = sgnf(vx[m]) * max_v;
                    if (fabsf(vy[m]) > max_v) vy[m] = sgnf(vy[m]) * max_v;

                    float dx = fminf(fmaxf(vx[m] * dt, -0.06f), 0.06f);
                    float dy = fminf(fmaxf(vy[m] * dt, -0.06f), 0.06f);
                    float dth = fminf(fmaxf(vt[m] * dt, -0.05f), 0.05f);

                    float ni = sx[i] + dx;
                    float nj = sy[i] + dy;
                    float nt = st[i] + dth;
                    if (!isfinite(ni) || !isfinite(nj) || !isfinite(nt)) {
                        my_bad = 1;
                        continue;
                    }
                    if (nt > 0.785398f) nt -= 1.5707963f;
                    if (nt < -0.785398f) nt += 1.5707963f;
                    sx[i] = ni;
                    sy[i] = nj;
                    st[i] = nt;
                    __sincosf(nt, &ss[i], &sc[i]);
                }
                if (my_bad) s_bad = 1;
                __syncthreads();
                if (s_bad) break;

                compute_forces(n, eff_side, 0.5f * s_L, k_pair, k_wall,
                               sx, sy, st, sc, ss, fx, fy, ft, local_ov, local_wv, local_bad);
                if (local_bad) s_bad = 1;
                __syncthreads();
                if (s_bad) break;

                // Gentle late breathing only if still jammed near crystallization
                if (t > 0.80f && (step % 150 == 149)) {
                    float max_ov = block_reduce_max(local_ov, red);
                    if (tid == 0) {
                        if (max_ov > 0.04f) {
                            s_L = fminf(s_L + 0.02f, L_breath_cap);
                        }
                    }
                    __syncthreads();
                }
                continue;
            }

            // Stage 2: Zero-temperature Bitzek et al. (2006) FIRE step
            float dt = s_dt;
            float alpha = s_alpha;
            int my_bad = 0;
            for (int m = 0; m < MAX_OWN; ++m) {
                int i = tid + m * BLOCK_SIZE;
                if (i >= n) break;
                vx[m] += fx[m] * dt;
                vy[m] += fy[m] * dt;
                vt[m] += ft[m] * dt * 0.8f;

                float max_v = 0.08f / fmaxf(dt, 1e-4f);
                if (fabsf(vx[m]) > max_v) vx[m] = sgnf(vx[m]) * max_v;
                if (fabsf(vy[m]) > max_v) vy[m] = sgnf(vy[m]) * max_v;

                float dx = fminf(fmaxf(vx[m] * dt, -0.06f), 0.06f);
                float dy = fminf(fmaxf(vy[m] * dt, -0.06f), 0.06f);
                float dth = fminf(fmaxf(vt[m] * dt, -0.04f), 0.04f);

                float ni = sx[i] + dx;
                float nj = sy[i] + dy;
                float nt = st[i] + dth;
                if (!isfinite(ni) || !isfinite(nj) || !isfinite(nt)) {
                    my_bad = 1;
                    continue;
                }
                if (nt > 0.785398f) nt -= 1.5707963f;
                if (nt < -0.785398f) nt += 1.5707963f;
                sx[i] = ni;
                sy[i] = nj;
                st[i] = nt;
                __sincosf(nt, &ss[i], &sc[i]);
            }
            if (my_bad) s_bad = 1;
            __syncthreads();
            if (s_bad) break;

            compute_forces(n, eff_side, 0.5f * s_L, k_pair, k_wall,
                           sx, sy, st, sc, ss, fx, fy, ft, local_ov, local_wv, local_bad);
            if (local_bad) s_bad = 1;
            __syncthreads();
            if (s_bad) break;

            float p_loc = 0.0f, f2_loc = 0.0f, v2_loc = 0.0f;
            for (int m = 0; m < MAX_OWN; ++m) {
                int i = tid + m * BLOCK_SIZE;
                if (i >= n) break;
                p_loc += fx[m] * vx[m] + fy[m] * vy[m] + ft[m] * vt[m];
                f2_loc += fx[m] * fx[m] + fy[m] * fy[m] + ft[m] * ft[m];
                v2_loc += vx[m] * vx[m] + vy[m] * vy[m] + vt[m] * vt[m];
            }
            float P = block_reduce_sum(p_loc, red);
            float Fnorm = sqrtf(block_reduce_sum(f2_loc, red) + 1e-24f);
            float Vnorm = sqrtf(block_reduce_sum(v2_loc, red));

            if (P > 0.0f) {
                float ratio = (Fnorm > 1e-12f && isfinite(Fnorm) && isfinite(Vnorm)) ? (Vnorm / Fnorm) : 0.0f;
                for (int m = 0; m < MAX_OWN; ++m) {
                    int i = tid + m * BLOCK_SIZE;
                    if (i >= n) break;
                    vx[m] = (1.0f - alpha) * vx[m] + alpha * fx[m] * ratio;
                    vy[m] = (1.0f - alpha) * vy[m] + alpha * fy[m] * ratio;
                    vt[m] = (1.0f - alpha) * vt[m] + alpha * ft[m] * ratio;
                }
                if (tid == 0) {
                    s_npos++;
                    if (s_npos > 5) {
                        s_dt = fminf(s_dt * 1.10f, 0.045f);
                        s_alpha *= 0.99f;
                    }
                }
            } else {
                for (int m = 0; m < MAX_OWN; ++m) { vx[m] = vy[m] = vt[m] = 0.0f; }
                if (tid == 0) {
                    s_npos = 0;
                    s_dt = fmaxf(s_dt * 0.5f, 1.0e-3f);
                    s_alpha = 0.12f;
                }
            }
            __syncthreads();

            // Stage 2: exact bisection quench at eff_side=1.00010f
            if ((step - cur_s1) % 100 == 99 || step == total_steps - 1) {
                float max_ov = block_reduce_max(local_ov, red);
                float max_wv = block_reduce_max(local_wv, red);
                float worst = fmaxf(max_ov, max_wv);
                if (isfinite(worst) && worst < 8e-5f) {
                    int meas_bad = 0;
                    float l_meas = measure_block_L(n, sx, sy, sc, ss, red, meas_bad);
                    if (tid == 0) {
                        bool take = (!meas_bad && l_meas >= area_lb && isfinite(max_ov) && (l_meas < s_best_L || s_best_ov > 8e-5f));
                        s_save_best = take ? 1 : 0;
                        if (take) {
                            s_best_L = l_meas;
                            s_best_ov = max_ov;
                        }
                        s_L = fmaxf(L_min, s_L - s_step_l);
                        s_step_l = fminf(s_step_l * 1.2f, 0.04f);
                    }
                    __syncthreads();
                    if (s_save_best) {
                        for (int m = 0; m < MAX_OWN; ++m) {
                            int i = tid + m * BLOCK_SIZE;
                            if (i >= n) break;
                            out_x[base + i] = sx[i];
                            out_y[base + i] = sy[i];
                            out_t[base + i] = st[i];
                        }
                    }
                } else {
                    if (tid == 0) {
                        float bump = (max_ov > 6e-3f) ? 0.006f : (0.5f * s_step_l);
                        if (step < total_steps - 200) {
                            s_L = fminf(s_L + bump, L_breath_cap + 0.30f);
                        }
                        s_step_l = fmaxf(s_step_l * 0.5f, 5e-5f);
                    }
                }
                __syncthreads();
            }
        }
        if (s_bad) break;
    }

    if (s_bad) {
        if (tid == 0) {
            out_L_final[b] = 1e30f;
            out_max_ov[b] = 1e9f;
        }
        return;
    }

    if (s_best_ov > 1e20f) {
        float max_ov = block_reduce_max(local_ov, red);
        int meas_bad = 0;
        float l_meas = measure_block_L(n, sx, sy, sc, ss, red, meas_bad);
        if (tid == 0) {
            bool take = (!meas_bad && l_meas >= area_lb && isfinite(max_ov));
            s_save_best = take ? 1 : 0;
            if (take) {
                s_best_L = l_meas;
                s_best_ov = max_ov;
            } else {
                s_best_L = 1e30f;
                s_best_ov = 1e9f;
            }
        }
        __syncthreads();
        if (s_save_best) {
            for (int m = 0; m < MAX_OWN; ++m) {
                int i = tid + m * BLOCK_SIZE;
                if (i >= n) break;
                out_x[base + i] = sx[i];
                out_y[base + i] = sy[i];
                out_t[base + i] = st[i];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_L_final[b] = s_best_L;
        out_max_ov[b] = s_best_ov;
    }
}

static void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA ERROR (%s): %s\n", msg, cudaGetErrorString(err));
        exit(2);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <seeds.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    check_cuda(cudaSetDevice(0), "setDevice(0)");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties(0)");
    if (strstr(prop.name, "5060") == nullptr) {
        fprintf(stderr, "ABORT: GPU 0 is '%s', expected RTX 5060!\n", prop.name);
        return 3;
    }

    FILE* fin = fopen(argv[1], "rb");
    if (!fin) { perror("open seeds.bin"); return 1; }

    int32_t batch_size = 0, n = 0, s1 = 0, s2 = 0, num_hops = 1;
    float T_init = 0.0f, s_start = 0.74f;
    if (fread(&batch_size, 4, 1, fin) != 1 ||
        fread(&n, 4, 1, fin) != 1 ||
        fread(&s1, 4, 1, fin) != 1 ||
        fread(&s2, 4, 1, fin) != 1 ||
        fread(&num_hops, 4, 1, fin) != 1 ||
        fread(&T_init, 4, 1, fin) != 1 ||
        fread(&s_start, 4, 1, fin) != 1) {
        fprintf(stderr, "Bad seeds.bin header\n");
        return 1;
    }
    if (n <= 0 || n > MAX_N || batch_size <= 0) {
        fprintf(stderr, "Invalid dims: batch=%d n=%d\n", batch_size, n);
        return 1;
    }

    size_t total_sq = (size_t)batch_size * (size_t)n;
    std::vector<float> h_Li(batch_size), h_Lm(batch_size);
    std::vector<float> h_x(total_sq), h_y(total_sq), h_t(total_sq), h_p(total_sq);
    for (int b = 0; b < batch_size; ++b) {
        size_t off = (size_t)b * n;
        if (fread(&h_Li[b], 4, 1, fin) != 1 ||
            fread(&h_Lm[b], 4, 1, fin) != 1 ||
            fread(h_x.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_y.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_t.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_p.data() + off, 4, n, fin) != (size_t)n) {
            fprintf(stderr, "Short read at item %d\n", b);
            return 1;
        }
    }
    fclose(fin);

    float *d_Li, *d_Lm, *d_x, *d_y, *d_t, *d_oL, *d_oov, *d_ox, *d_oy, *d_ot;
    check_cuda(cudaMalloc(&d_Li, batch_size * 4), "malloc Li");
    check_cuda(cudaMalloc(&d_Lm, batch_size * 4), "malloc Lm");
    check_cuda(cudaMalloc(&d_x, total_sq * 4), "malloc x");
    check_cuda(cudaMalloc(&d_y, total_sq * 4), "malloc y");
    check_cuda(cudaMalloc(&d_t, total_sq * 4), "malloc t");
    check_cuda(cudaMalloc(&d_oL, batch_size * 4), "malloc oL");
    check_cuda(cudaMalloc(&d_oov, batch_size * 4), "malloc oov");
    check_cuda(cudaMalloc(&d_ox, total_sq * 4), "malloc ox");
    check_cuda(cudaMalloc(&d_oy, total_sq * 4), "malloc oy");
    check_cuda(cudaMalloc(&d_ot, total_sq * 4), "malloc ot");

    check_cuda(cudaMemcpy(d_Li, h_Li.data(), batch_size * 4, cudaMemcpyHostToDevice), "cpy Li");
    check_cuda(cudaMemcpy(d_Lm, h_Lm.data(), batch_size * 4, cudaMemcpyHostToDevice), "cpy Lm");
    check_cuda(cudaMemcpy(d_x, h_x.data(), total_sq * 4, cudaMemcpyHostToDevice), "cpy x");
    check_cuda(cudaMemcpy(d_y, h_y.data(), total_sq * 4, cudaMemcpyHostToDevice), "cpy y");
    check_cuda(cudaMemcpy(d_t, h_t.data(), total_sq * 4, cudaMemcpyHostToDevice), "cpy t");

    auto t0 = std::chrono::steady_clock::now();
    gpu_fluid_kernel<<<batch_size, BLOCK_SIZE>>>(
        batch_size, n, s1, s2, num_hops, T_init, s_start,
        d_Li, d_Lm, d_x, d_y, d_t, d_oL, d_oov, d_ox, d_oy, d_ot
    );
    check_cuda(cudaGetLastError(), "kernel launch");
    check_cuda(cudaDeviceSynchronize(), "kernel sync");
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> h_oL(batch_size), h_oov(batch_size);
    std::vector<float> h_ox(total_sq), h_oy(total_sq), h_ot(total_sq);
    check_cuda(cudaMemcpy(h_oL.data(), d_oL, batch_size * 4, cudaMemcpyDeviceToHost), "cpy oL");
    check_cuda(cudaMemcpy(h_oov.data(), d_oov, batch_size * 4, cudaMemcpyDeviceToHost), "cpy oov");
    check_cuda(cudaMemcpy(h_ox.data(), d_ox, total_sq * 4, cudaMemcpyDeviceToHost), "cpy ox");
    check_cuda(cudaMemcpy(h_oy.data(), d_oy, total_sq * 4, cudaMemcpyDeviceToHost), "cpy oy");
    check_cuda(cudaMemcpy(h_ot.data(), d_ot, total_sq * 4, cudaMemcpyDeviceToHost), "cpy ot");

    int feas = 0, bad = 0;
    float best_L = 1e30f;
    for (int b = 0; b < batch_size; ++b) {
        if (!std::isfinite(h_oL[b]) || h_oov[b] > 1e8f) {
            bad++;
        } else if (h_oov[b] < 1e-4f) {
            feas++;
            if (h_oL[b] < best_L) best_L = h_oL[b];
        }
    }
    printf(
        "FLUID GPU=%s n=%d batch=%d s_start=%.2f steps=%d+%d hops=%d dt=%.3fs (%.1f seeds/s) feas(<1e-4)=%d bad=%d best_L=%.6f\n",
        prop.name, n, batch_size, s_start, s1, s2, num_hops, dt, batch_size / std::max(dt, 1e-6),
        feas, bad, (feas > 0) ? best_L : -1.0f
    );

    FILE* fout = fopen(argv[2], "wb");
    if (!fout) { perror("open out.bin"); return 1; }
    for (int b = 0; b < batch_size; ++b) {
        size_t off = (size_t)b * n;
        fwrite(&h_oL[b], 4, 1, fout);
        fwrite(&h_oov[b], 4, 1, fout);
        fwrite(h_ox.data() + off, 4, n, fout);
        fwrite(h_oy.data() + off, 4, n, fout);
        fwrite(h_ot.data() + off, 4, n, fout);
    }
    fclose(fout);

    cudaFree(d_Li); cudaFree(d_Lm); cudaFree(d_x); cudaFree(d_y); cudaFree(d_t);
    cudaFree(d_oL); cudaFree(d_oov); cudaFree(d_ox); cudaFree(d_oy); cudaFree(d_ot);
    return 0;
}
