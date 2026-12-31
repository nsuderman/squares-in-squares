// Blackwell sm_120 (RTX 5060 Ti) Parallel-Tempering Metropolis SA v2:
//   - L1 overlap energy: E = sum(ov_ij) + W_WALL * sum(wv_i) (non-vanishing restoring force near ov=0!)
//   - Variable-box NPT breathing moves (enthalpy H = E + pressure * max(0, L - L_min))
//   - Automatic temperature-ladder adaptation (targets swap_acc ~ 30-45% across all rungs!)
//   - Tracks best LOWEST-L feasible (ov < 1e-4) AND lowest-ov below L_ref snapshot!
// Safety rule: ALWAYS pins to GPU 0 and aborts if device 0 is not an RTX 5060.
//
// Input binary format (seeds.bin):
//   int32 num_islands, int32 num_temps, int32 n, int32 num_rounds, int32 moves_per_round
//   float T_min, float T_max, float eff_side, float band_angle_rad, float pressure, float L_slack_max, uint32 base_seed
//   For each replica b in [0, num_islands * num_temps):
//     float L_init, float L_min
//     float x[n], y[n], theta[n]
//
// Output binary format (out.bin):
//   For each replica b in [0, num_islands * num_temps):
//     float best_L, float best_E, float best_max_ov
//     float best_x[n], best_y[n], best_theta[n]

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

#define MAX_N 1024
#define BLOCK_SIZE 256
#define HOT_CAP 32
#define W_WALL 2.5f
#define HALF_PI_F 1.5707963267948966f
#define QRTR_PI_F 0.7853981633974483f
#define INV_HALF_PI_F 0.6366197723675814f

__device__ __forceinline__ uint32_t wang_hash(uint32_t x) {
    x = (x ^ 61u) ^ (x >> 16);
    x *= 9u;
    x = x ^ (x >> 4);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15);
    return x ? x : 1u;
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

__device__ __forceinline__ float wrap_pi4(float a) {
    return a - HALF_PI_F * floorf((a + QRTR_PI_F) * INV_HALF_PI_F);
}

__device__ __forceinline__ float reflect_box(float v, float half_l) {
    if (half_l <= 0.0f) return 0.0f;
    if (v > half_l) v = 2.0f * half_l - v;
    else if (v < -half_l) v = -2.0f * half_l - v;
    return fminf(fmaxf(v, -half_l), half_l);
}

__device__ __forceinline__ float pair_ov(
    float xi, float yi, float ci, float si,
    float xj, float yj, float cj, float sj,
    float h, float max_d2
) {
    float dx = xj - xi;
    float dy = yj - yi;
    float d2 = dx * dx + dy * dy;
    if (d2 >= max_d2) return 0.0f;

    float cdt = cj * ci + sj * si;
    float sdt = sj * ci - cj * si;
    float limit = h * (1.0f + fabsf(cdt) + fabsf(sdt));

    float o0 = limit - fabsf(dx * ci + dy * si);
    if (o0 <= 0.0f) return 0.0f;
    float o1 = limit - fabsf(-dx * si + dy * ci);
    if (o1 <= 0.0f) return 0.0f;
    float o2 = limit - fabsf(dx * cj + dy * sj);
    if (o2 <= 0.0f) return 0.0f;
    float o3 = limit - fabsf(-dx * sj + dy * cj);
    if (o3 <= 0.0f) return 0.0f;

    return fminf(fminf(o0, o1), fminf(o2, o3));
}

// L1 wall energy
__device__ __forceinline__ float wall_e_l1(float x, float y, float c, float s, float half_l, float hw) {
    float r = hw * (fabsf(c) + fabsf(s));
    float e = 0.0f;
    float v0 = r - x - half_l; if (v0 > 0.0f) e += v0;
    float v1 = x + r - half_l; if (v1 > 0.0f) e += v1;
    float v2 = r - y - half_l; if (v2 > 0.0f) e += v2;
    float v3 = y + r - half_l; if (v3 > 0.0f) e += v3;
    return W_WALL * e;
}

__device__ __forceinline__ float wall_max_v(float x, float y, float c, float s, float half_l, float hw) {
    float r = hw * (fabsf(c) + fabsf(s));
    float m = 0.0f;
    m = fmaxf(m, r - x - half_l);
    m = fmaxf(m, x + r - half_l);
    m = fmaxf(m, r - y - half_l);
    m = fmaxf(m, y + r - half_l);
    return m;
}

__device__ __forceinline__ float block_sum_256(float val, float* red) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    unsigned mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(mask, val, off);
    if (lane == 0) red[warp] = val;
    __syncthreads();
    float sum = 0.0f;
    if (warp == 0) {
        sum = (lane < (BLOCK_SIZE >> 5)) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_down_sync(mask, sum, off);
        if (lane == 0) red[0] = sum;
    }
    __syncthreads();
    float res = red[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_max_256(float val, float* red) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    unsigned mask = 0xFFFFFFFFu;
    val = isfinite(val) ? val : 1e20f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(mask, val, off));
    if (lane == 0) red[warp] = val;
    __syncthreads();
    float mx = 0.0f;
    if (warp == 0) {
        mx = (lane < (BLOCK_SIZE >> 5)) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_down_sync(mask, mx, off));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    float res = red[0];
    __syncthreads();
    return res;
}

struct PropState {
    int type;   // 0=local, 1=orient snap/flip, 2=teleport, 3=pair swap, 4=box NPT breathe
    int i, j;
    float ox, oy, ot, oc, os;
    float nx, ny, nt, nc, ns;
    float oxj, oyj, otj, ocj, osj;
    float nxj, nyj, ntj, ncj, nsj;
    float new_L, scale_xy;
};

__device__ void compute_exact_energy_l1(
    int n, int n_tiles, float half_l, float h, float hw, float max_d2,
    const float* sx, const float* sy, const float* sc, const float* ss,
    float* red, int* hot_idx, int* hot_cnt,
    float &out_E, float &out_max_ov
) {
    int tid = threadIdx.x;
    float loc_e = 0.0f;
    float loc_max_ov = 0.0f;

    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i >= n) break;
        float xi = sx[i], yi = sy[i], ci = sc[i], si = ss[i];
        float wi = wall_e_l1(xi, yi, ci, si, half_l, hw);
        float wmv = wall_max_v(xi, yi, ci, si, half_l, hw);
        loc_e += wi;
        loc_max_ov = fmaxf(loc_max_ov, wmv);

        float sq_e = 0.0f;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float ov = pair_ov(xi, yi, ci, si, sx[j], sy[j], sc[j], ss[j], h, max_d2);
            if (ov > 0.0f) {
                sq_e += ov;
                loc_max_ov = fmaxf(loc_max_ov, ov);
                if (j > i) loc_e += ov;
            }
        }
        if (sq_e + wi > 1e-6f) {
            int pos = atomicAdd(hot_cnt, 1);
            if (pos < HOT_CAP) hot_idx[pos] = i;
        }
    }
    out_E = block_sum_256(loc_e, red);
    out_max_ov = block_max_256(loc_max_ov, red);
}

__global__ void ptsa_init_kernel(
    int batch_size, int n, float eff_side, float pressure,
    const float* __restrict__ d_L,
    const float* __restrict__ d_Lm,
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_t,
    float* __restrict__ d_H,
    float* __restrict__ d_E,
    float* __restrict__ d_max_ov,
    float* __restrict__ d_best_L,
    float* __restrict__ d_best_E,
    float* __restrict__ d_best_max_ov,
    float* __restrict__ d_best_x,
    float* __restrict__ d_best_y,
    float* __restrict__ d_best_t,
    int* __restrict__ d_hot_idx,
    int* __restrict__ d_hot_cnt
) {
    int b = blockIdx.x;
    if (b >= batch_size) return;
    int tid = threadIdx.x;
    int n_tiles = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t base = (size_t)b * n;

    __shared__ float sx[MAX_N], sy[MAX_N], st[MAX_N], sc[MAX_N], ss[MAX_N];
    __shared__ float red[32];
    __shared__ int hot_idx[HOT_CAP];
    __shared__ int hot_cnt;

    if (tid == 0) hot_cnt = 0;
    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i < n) {
            float ti = wrap_pi4(d_t[base + i]);
            sx[i] = d_x[base + i];
            sy[i] = d_y[base + i];
            st[i] = ti;
            __sincosf(ti, &ss[i], &sc[i]);
        }
    }
    __syncthreads();

    float L = d_L[b];
    float half_l = 0.5f * L;
    float h = 0.5f * eff_side;
    float hw = 0.5f * fminf(eff_side, 1.0f);
    float max_d2 = eff_side * eff_side * 2.04f;

    float E, max_ov;
    compute_exact_energy_l1(n, n_tiles, half_l, h, hw, max_d2, sx, sy, sc, ss, red, hot_idx, &hot_cnt, E, max_ov);
    float H = E + pressure * fmaxf(0.0f, L - d_Lm[b]);

    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i < n) {
            d_best_x[base + i] = sx[i];
            d_best_y[base + i] = sy[i];
            d_best_t[base + i] = st[i];
        }
    }
    if (tid < HOT_CAP && tid < min(hot_cnt, HOT_CAP)) {
        d_hot_idx[b * HOT_CAP + tid] = hot_idx[tid];
    }
    if (tid == 0) {
        d_H[b] = H;
        d_E[b] = E;
        d_max_ov[b] = max_ov;
        d_best_L[b] = L;
        d_best_E[b] = E;
        d_best_max_ov[b] = max_ov;
        d_hot_cnt[b] = min(hot_cnt, HOT_CAP);
    }
}

__global__ void ptsa_round_kernel(
    int batch_size, int n, int moves_per_round,
    float eff_side, float band_angle_rad, float pressure, float L_slack_max,
    const float* __restrict__ d_T_slot,
    const int* __restrict__ d_rep_to_slot,
    const float* __restrict__ d_Lm,
    float* __restrict__ d_L,
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_t,
    float* __restrict__ d_H,
    float* __restrict__ d_E,
    float* __restrict__ d_max_ov,
    float* __restrict__ d_best_L,
    float* __restrict__ d_best_E,
    float* __restrict__ d_best_max_ov,
    float* __restrict__ d_best_x,
    float* __restrict__ d_best_y,
    float* __restrict__ d_best_t,
    int* __restrict__ d_hot_idx,
    int* __restrict__ d_hot_cnt,
    uint32_t* __restrict__ d_rng,
    unsigned long long* __restrict__ d_acc_moves
) {
    int b = blockIdx.x;
    if (b >= batch_size) return;
    int tid = threadIdx.x;
    int n_tiles = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t base = (size_t)b * n;

    __shared__ float sx[MAX_N], sy[MAX_N], st[MAX_N], sc[MAX_N], ss[MAX_N];
    __shared__ float red[32];
    __shared__ int hot_idx[HOT_CAP];
    __shared__ int hot_cnt;
    __shared__ float s_L;
    __shared__ float s_cur_E;
    __shared__ PropState P;

    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i < n) {
            float ti = d_t[base + i];
            sx[i] = d_x[base + i];
            sy[i] = d_y[base + i];
            st[i] = ti;
            __sincosf(ti, &ss[i], &sc[i]);
        }
    }
    if (tid == 0) {
        hot_cnt = min(d_hot_cnt[b], HOT_CAP);
        s_L = d_L[b];
        s_cur_E = d_E[b];
    }
    if (tid < HOT_CAP) hot_idx[tid] = d_hot_idx[b * HOT_CAP + tid];
    __syncthreads();

    float L_min = d_Lm[b];
    float L_max = L_min + L_slack_max;
    float h = 0.5f * eff_side;
    float hw = 0.5f * fminf(eff_side, 1.0f);
    float max_d2 = eff_side * eff_side * 2.04f;

    int slot = d_rep_to_slot[b];
    float T = d_T_slot[slot];
    float inv_T = 1.0f / T;
    // Step sizes scale linearly/sublinearly with L1 temperature T
    float s_pos = fminf(0.32f, fmaxf(0.0004f, 0.0004f + 1.8f * T));
    float s_ang = fminf(0.45f, fmaxf(0.0008f, 0.0008f + 4.0f * T));
    float s_box = fminf(0.015f, fmaxf(0.0002f, 0.0002f + 0.08f * T));

    uint32_t rng = 1u;
    unsigned long long local_acc = 0ull;
    if (tid == 0) rng = d_rng[b];

    for (int mv = 0; mv < moves_per_round; ++mv) {
        float L_cur = s_L;
        float half_l = 0.5f * L_cur;
        float inner_half = fmaxf(0.0f, half_l - 0.5f);

        if (tid == 0) {
            float u = rng_uni(rng);
            if (u < 0.54f) {
                P.type = 0;
                int i = (int)(rng_step(rng) % (uint32_t)n);
                P.i = i; P.j = -1;
                P.ox = sx[i]; P.oy = sy[i]; P.ot = st[i]; P.oc = sc[i]; P.os = ss[i];
                float scale = (rng_uni(rng) < 0.25f) ? 0.12f : 1.0f;
                P.nx = reflect_box(P.ox + rng_sym(rng) * s_pos * scale, half_l);
                P.ny = reflect_box(P.oy + rng_sym(rng) * s_pos * scale, half_l);
                P.nt = wrap_pi4(P.ot + rng_sym(rng) * s_ang * scale);
                __sincosf(P.nt, &P.ns, &P.nc);
            } else if (u < 0.68f) {
                P.type = 1;
                int hc = hot_cnt;
                int i = (hc > 0 && rng_uni(rng) < 0.5f)
                    ? hot_idx[rng_step(rng) % (uint32_t)hc]
                    : (int)(rng_step(rng) % (uint32_t)n);
                P.i = i; P.j = -1;
                P.ox = sx[i]; P.oy = sy[i]; P.ot = st[i]; P.oc = sc[i]; P.os = ss[i];
                float pj = 0.15f * s_pos;
                P.nx = reflect_box(P.ox + rng_sym(rng) * pj, half_l);
                P.ny = reflect_box(P.oy + rng_sym(rng) * pj, half_l);
                uint32_t pick = rng_step(rng) % 5u;
                float nt = 0.0f;
                if (pick == 0u) nt = 0.0f;
                else if (pick == 1u) nt = band_angle_rad;
                else if (pick == 2u) nt = -band_angle_rad;
                else if (pick == 3u) nt = -P.ot;
                else nt = P.ot + rng_sym(rng) * QRTR_PI_F;
                P.nt = wrap_pi4(nt);
                __sincosf(P.nt, &P.ns, &P.nc);
            } else if (u < 0.80f) {
                P.type = 2;
                int i = (int)(rng_step(rng) % (uint32_t)n);
                P.i = i; P.j = -1;
                P.ox = sx[i]; P.oy = sy[i]; P.ot = st[i]; P.oc = sc[i]; P.os = ss[i];
                P.nx = rng_sym(rng) * inner_half;
                P.ny = rng_sym(rng) * inner_half;
                uint32_t pick = rng_step(rng) % 4u;
                float nt = 0.0f;
                if (pick == 0u) nt = 0.0f;
                else if (pick == 1u) nt = band_angle_rad;
                else if (pick == 2u) nt = -band_angle_rad;
                else nt = rng_sym(rng) * QRTR_PI_F;
                P.nt = wrap_pi4(nt);
                __sincosf(P.nt, &P.ns, &P.nc);
            } else if (u < 0.94f && n >= 2) {
                P.type = 3;
                int i = (int)(rng_step(rng) % (uint32_t)n);
                int j = (int)(rng_step(rng) % (uint32_t)(n - 1));
                if (j >= i) j++;
                P.i = i; P.j = j;
                P.ox = sx[i]; P.oy = sy[i]; P.ot = st[i]; P.oc = sc[i]; P.os = ss[i];
                P.oxj = sx[j]; P.oyj = sy[j]; P.otj = st[j]; P.ocj = sc[j]; P.osj = ss[j];
                if (rng_uni(rng) < 0.5f) {
                    P.nx = P.oxj; P.ny = P.oyj; P.nt = P.ot; P.nc = P.oc; P.ns = P.os;
                    P.nxj = P.ox; P.nyj = P.oy; P.ntj = P.otj; P.ncj = P.ocj; P.nsj = P.osj;
                } else {
                    P.nx = P.ox; P.ny = P.oy; P.nt = P.otj; P.nc = P.ocj; P.ns = P.osj;
                    P.nxj = P.oxj; P.nyj = P.oyj; P.ntj = P.ot; P.ncj = P.oc; P.nsj = P.os;
                }
            } else {
                // Move 4: Variable-box NPT breathing move (scales centers isotropically)
                P.type = 4;
                P.i = -1; P.j = -1;
                float nL = fminf(fmaxf(L_cur + rng_sym(rng) * s_box, L_min), L_max);
                P.new_L = nL;
                P.scale_xy = nL / L_cur;
            }
        }
        __syncthreads();

        if (P.type == 4) {
            float nL = P.new_L;
            float scxy = P.scale_xy;
            float nhalf = 0.5f * nL;
            float loc_new_e = 0.0f;
            for (int m = 0; m < n_tiles; ++m) {
                int i = tid + m * BLOCK_SIZE;
                if (i >= n) break;
                float xi = sx[i] * scxy, yi = sy[i] * scxy, ci = sc[i], si = ss[i];
                loc_new_e += wall_e_l1(xi, yi, ci, si, nhalf, hw);
                for (int j = i + 1; j < n; ++j) {
                    loc_new_e += pair_ov(xi, yi, ci, si, sx[j] * scxy, sy[j] * scxy, sc[j], ss[j], h, max_d2);
                }
            }
            float new_E = block_sum_256(loc_new_e, red);
            if (tid == 0) {
                float dH = (new_E - s_cur_E) + pressure * (nL - L_cur);
                bool acc = (dH <= 0.0f);
                if (!acc) {
                    float x = -dH * inv_T;
                    if (x > -40.0f && rng_uni(rng) < __expf(x)) acc = true;
                }
                P.i = acc ? 1 : 0;
                if (acc) {
                    s_L = nL;
                    s_cur_E = new_E;
                    local_acc++;
                }
            }
            __syncthreads();
            if (P.i == 1) {
                for (int m = 0; m < n_tiles; ++m) {
                    int i = tid + m * BLOCK_SIZE;
                    if (i < n) {
                        sx[i] *= scxy;
                        sy[i] *= scxy;
                    }
                }
            }
            __syncthreads();
            continue;
        }

        int pi = P.i, pj = P.j;
        float ox = P.ox, oy = P.oy, oc = P.oc, os = P.os;
        float nx = P.nx, ny = P.ny, nc = P.nc, ns = P.ns;

        float loc_dE = 0.0f, loc_new_ei = 0.0f;
        if (P.type != 3) {
            for (int m = 0; m < n_tiles; ++m) {
                int k = tid + m * BLOCK_SIZE;
                if (k >= n || k == pi) continue;
                float xk = sx[k], yk = sy[k], ck = sc[k], sk = ss[k];
                float ov_old = pair_ov(ox, oy, oc, os, xk, yk, ck, sk, h, max_d2);
                float ov_new = pair_ov(nx, ny, nc, ns, xk, yk, ck, sk, h, max_d2);
                loc_dE += ov_new - ov_old;
                loc_new_ei += ov_new;
            }
        } else {
            float oxj = P.oxj, oyj = P.oyj, ocj = P.ocj, osj = P.osj;
            float nxj = P.nxj, nyj = P.nyj, ncj = P.ncj, nsj = P.nsj;
            for (int m = 0; m < n_tiles; ++m) {
                int k = tid + m * BLOCK_SIZE;
                if (k >= n || k == pi || k == pj) continue;
                float xk = sx[k], yk = sy[k], ck = sc[k], sk = ss[k];
                float oo_i = pair_ov(ox, oy, oc, os, xk, yk, ck, sk, h, max_d2);
                float on_i = pair_ov(nx, ny, nc, ns, xk, yk, ck, sk, h, max_d2);
                float oo_j = pair_ov(oxj, oyj, ocj, osj, xk, yk, ck, sk, h, max_d2);
                float on_j = pair_ov(nxj, nyj, ncj, nsj, xk, yk, ck, sk, h, max_d2);
                loc_dE += (on_i - oo_i) + (on_j - oo_j);
                loc_new_ei += on_i;
            }
        }

        float dE = block_sum_256(loc_dE, red);
        float new_ei_sum = (P.type != 3) ? block_sum_256(loc_new_ei, red) : 0.0f;

        if (tid == 0) {
            float w_old = wall_e_l1(ox, oy, oc, os, half_l, hw);
            float w_new = wall_e_l1(nx, ny, nc, ns, half_l, hw);
            dE += (w_new - w_old);
            if (P.type == 3) {
                float wj_old = wall_e_l1(P.oxj, P.oyj, P.ocj, P.osj, half_l, hw);
                float wj_new = wall_e_l1(P.nxj, P.nyj, P.ncj, P.nsj, half_l, hw);
                float pij_old = pair_ov(ox, oy, oc, os, P.oxj, P.oyj, P.ocj, P.osj, h, max_d2);
                float pij_new = pair_ov(nx, ny, nc, ns, P.nxj, P.nyj, P.ncj, P.nsj, h, max_d2);
                dE += (wj_new - wj_old) + (pij_new - pij_old);
            }
            bool acc = (dE <= 0.0f);
            if (!acc) {
                float x = -dE * inv_T;
                if (x > -40.0f && rng_uni(rng) < __expf(x)) acc = true;
            }
            if (acc) {
                sx[pi] = nx; sy[pi] = ny; st[pi] = P.nt; sc[pi] = nc; ss[pi] = ns;
                if (P.type == 3) {
                    sx[pj] = P.nxj; sy[pj] = P.nyj; st[pj] = P.ntj; sc[pj] = P.ncj; ss[pj] = P.nsj;
                } else if (new_ei_sum + w_new > 1e-6f) {
                    if (hot_cnt < HOT_CAP) hot_idx[hot_cnt++] = pi;
                    else hot_idx[rng_step(rng) % HOT_CAP] = pi;
                }
                s_cur_E = fmaxf(0.0f, s_cur_E + dE);
                local_acc++;
            }
        }
        __syncthreads();
    }

    if (tid == 0) hot_cnt = 0;
    __syncthreads();
    float L_end = s_L;
    float E_exact, max_ov_exact;
    compute_exact_energy_l1(n, n_tiles, 0.5f * L_end, h, hw, max_d2, sx, sy, sc, ss, red, hot_idx, &hot_cnt, E_exact, max_ov_exact);
    float H_exact = E_exact + pressure * fmaxf(0.0f, L_end - L_min);

    float prev_bov = d_best_max_ov[b];
    float prev_bL = d_best_L[b];
    bool is_feas = (max_ov_exact < 1e-4f);
    bool was_feas = (prev_bov < 1e-4f);
    bool is_best = (is_feas && (!was_feas || L_end < prev_bL - 1e-6f))
        || (!is_feas && !was_feas && (max_ov_exact < prev_bov - 1e-6f || (fabsf(max_ov_exact - prev_bov) <= 1e-6f && L_end < prev_bL)));

    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i < n) {
            d_x[base + i] = sx[i];
            d_y[base + i] = sy[i];
            d_t[base + i] = st[i];
            if (is_best) {
                d_best_x[base + i] = sx[i];
                d_best_y[base + i] = sy[i];
                d_best_t[base + i] = st[i];
            }
        }
    }
    if (tid < HOT_CAP && tid < min(hot_cnt, HOT_CAP)) {
        d_hot_idx[b * HOT_CAP + tid] = hot_idx[tid];
    }
    if (tid == 0) {
        d_L[b] = L_end;
        d_H[b] = H_exact;
        d_E[b] = E_exact;
        d_max_ov[b] = max_ov_exact;
        if (is_best) {
            d_best_L[b] = L_end;
            d_best_E[b] = E_exact;
            d_best_max_ov[b] = max_ov_exact;
        }
        d_hot_cnt[b] = min(hot_cnt, HOT_CAP);
        d_rng[b] = rng;
        d_acc_moves[b] += local_acc;
    }
}

__global__ void pt_exchange_kernel(
    int num_islands, int num_temps, int parity,
    const float* __restrict__ d_T_slot,
    const float* __restrict__ d_H,
    int* __restrict__ d_slot_to_rep,
    int* __restrict__ d_rep_to_slot,
    uint32_t* __restrict__ d_isl_rng,
    unsigned long long* __restrict__ d_swap_att,
    unsigned long long* __restrict__ d_swap_acc,
    unsigned long long* __restrict__ d_pair_att,
    unsigned long long* __restrict__ d_pair_acc
) {
    int isl = blockIdx.x;
    if (isl >= num_islands || threadIdx.x != 0) return;
    uint32_t rng = d_isl_rng[isl];
    int off = isl * num_temps;
    unsigned long long tot_att = 0ull, tot_acc = 0ull;

    for (int r = parity; r + 1 < num_temps; r += 2) {
        int b0 = d_slot_to_rep[off + r];
        int b1 = d_slot_to_rep[off + r + 1];
        float dBeta = (1.0f / d_T_slot[r]) - (1.0f / d_T_slot[r + 1]);
        float delta = dBeta * (d_H[b0] - d_H[b1]);
        tot_att++;
        atomicAdd(&d_pair_att[r], 1ull);
        bool do_swap = (delta >= 0.0f);
        if (!do_swap && delta > -40.0f && rng_uni(rng) < __expf(delta)) do_swap = true;
        if (do_swap) {
            d_slot_to_rep[off + r] = b1;
            d_slot_to_rep[off + r + 1] = b0;
            d_rep_to_slot[b0] = r + 1;
            d_rep_to_slot[b1] = r;
            tot_acc++;
            atomicAdd(&d_pair_acc[r], 1ull);
        }
    }
    d_isl_rng[isl] = rng;
    atomicAdd(d_swap_att, tot_att);
    atomicAdd(d_swap_acc, tot_acc);
}

static void check_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA ERROR (%s): %s\n", msg, cudaGetErrorString(err));
        exit(2);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "Usage: %s <seeds.bin> <out.bin>\n", argv[0]); return 1; }
    check_cuda(cudaSetDevice(0), "setDevice(0)");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties(0)");
    if (strstr(prop.name, "5060") == nullptr) {
        fprintf(stderr, "ABORT: GPU 0 is '%s', expected RTX 5060!\n", prop.name);
        return 3;
    }

    FILE* fin = fopen(argv[1], "rb");
    if (!fin) { perror("open seeds.bin"); return 1; }
    int32_t num_islands = 0, num_temps = 0, n = 0, num_rounds = 0, moves_per_round = 0;
    float T_min = 0.0f, T_max = 0.0f, eff_side = 1.00012f, band_ang = 0.4f, pressure = 8.0f, L_slack = 0.025f;
    uint32_t base_seed = 0u;
    if (fread(&num_islands, 4, 1, fin) != 1 || fread(&num_temps, 4, 1, fin) != 1 ||
        fread(&n, 4, 1, fin) != 1 || fread(&num_rounds, 4, 1, fin) != 1 ||
        fread(&moves_per_round, 4, 1, fin) != 1 || fread(&T_min, 4, 1, fin) != 1 ||
        fread(&T_max, 4, 1, fin) != 1 || fread(&eff_side, 4, 1, fin) != 1 ||
        fread(&band_ang, 4, 1, fin) != 1 || fread(&pressure, 4, 1, fin) != 1 ||
        fread(&L_slack, 4, 1, fin) != 1 || fread(&base_seed, 4, 1, fin) != 1) {
        fprintf(stderr, "Bad seeds.bin header\n"); return 1;
    }
    int batch = num_islands * num_temps;
    if (num_islands <= 0 || num_temps <= 0 || n <= 0 || n > MAX_N || num_rounds <= 0 || moves_per_round <= 0) {
        fprintf(stderr, "Invalid dims\n"); return 1;
    }
    size_t tot_sq = (size_t)batch * n;
    std::vector<float> h_L(batch), h_Lm(batch), h_x(tot_sq), h_y(tot_sq), h_t(tot_sq);
    for (int b = 0; b < batch; ++b) {
        size_t off = (size_t)b * n;
        if (fread(&h_L[b], 4, 1, fin) != 1 || fread(&h_Lm[b], 4, 1, fin) != 1 ||
            fread(h_x.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_y.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_t.data() + off, 4, n, fin) != (size_t)n) {
            fprintf(stderr, "Short read at %d\n", b); return 1;
        }
    }
    fclose(fin);

    // Initial geometric ladder
    std::vector<float> h_T_slot(num_temps);
    for (int r = 0; r < num_temps; ++r) {
        h_T_slot[r] = (num_temps == 1) ? T_min : T_min * powf(T_max / T_min, (float)r / (float)(num_temps - 1));
    }
    std::vector<int> h_s2r(batch), h_r2s(batch);
    std::vector<uint32_t> h_rng(batch), h_isl_rng(num_islands);
    for (int isl = 0; isl < num_islands; ++isl) {
        uint32_t s = (base_seed ^ ((uint32_t)(isl + 1) * 0x9E3779B9u));
        s = (s ^ 61u) ^ (s >> 16); s *= 9u; s ^= s >> 4; s *= 0x27d4eb2du; s ^= s >> 15;
        h_isl_rng[isl] = s ? s : 12345u;
        for (int r = 0; r < num_temps; ++r) {
            int b = isl * num_temps + r;
            h_s2r[b] = b; h_r2s[b] = r;
            uint32_t rs = (base_seed ^ ((uint32_t)(b + 1) * 0x85EBCA6Bu));
            rs = (rs ^ 61u) ^ (rs >> 16); rs *= 9u; rs ^= rs >> 4; rs *= 0x27d4eb2du; rs ^= rs >> 15;
            h_rng[b] = rs ? rs : (uint32_t)(b + 7919);
        }
    }

    float *d_T, *d_L, *d_Lm, *d_x, *d_y, *d_t, *d_H, *d_E, *d_ov, *d_bL, *d_bE, *d_bov, *d_bx, *d_by, *d_bt;
    int *d_s2r, *d_r2s, *d_hidx, *d_hcnt;
    uint32_t *d_rng, *d_irng;
    unsigned long long *d_satt, *d_sacc, *d_patt, *d_pacc, *d_amv;
    check_cuda(cudaMalloc(&d_T, num_temps * 4), "mT");
    check_cuda(cudaMalloc(&d_L, batch * 4), "mL"); check_cuda(cudaMalloc(&d_Lm, batch * 4), "mLm");
    check_cuda(cudaMalloc(&d_x, tot_sq * 4), "mx"); check_cuda(cudaMalloc(&d_y, tot_sq * 4), "my"); check_cuda(cudaMalloc(&d_t, tot_sq * 4), "mt");
    check_cuda(cudaMalloc(&d_H, batch * 4), "mH"); check_cuda(cudaMalloc(&d_E, batch * 4), "mE"); check_cuda(cudaMalloc(&d_ov, batch * 4), "mov");
    check_cuda(cudaMalloc(&d_bL, batch * 4), "mbL"); check_cuda(cudaMalloc(&d_bE, batch * 4), "mbE"); check_cuda(cudaMalloc(&d_bov, batch * 4), "mbov");
    check_cuda(cudaMalloc(&d_bx, tot_sq * 4), "mbx"); check_cuda(cudaMalloc(&d_by, tot_sq * 4), "mby"); check_cuda(cudaMalloc(&d_bt, tot_sq * 4), "mbt");
    check_cuda(cudaMalloc(&d_s2r, batch * 4), "ms2r"); check_cuda(cudaMalloc(&d_r2s, batch * 4), "mr2s");
    check_cuda(cudaMalloc(&d_hidx, (size_t)batch * HOT_CAP * 4), "mhidx"); check_cuda(cudaMalloc(&d_hcnt, batch * 4), "mhcnt");
    check_cuda(cudaMalloc(&d_rng, batch * 4), "mrng"); check_cuda(cudaMalloc(&d_irng, num_islands * 4), "mirng");
    check_cuda(cudaMalloc(&d_satt, 8), "msatt"); check_cuda(cudaMalloc(&d_sacc, 8), "msacc");
    check_cuda(cudaMalloc(&d_patt, num_temps * 8), "mpatt"); check_cuda(cudaMalloc(&d_pacc, num_temps * 8), "mpacc");
    check_cuda(cudaMalloc(&d_amv, batch * 8), "mamv");

    check_cuda(cudaMemcpy(d_T, h_T_slot.data(), num_temps * 4, cudaMemcpyHostToDevice), "cT");
    check_cuda(cudaMemcpy(d_L, h_L.data(), batch * 4, cudaMemcpyHostToDevice), "cL");
    check_cuda(cudaMemcpy(d_Lm, h_Lm.data(), batch * 4, cudaMemcpyHostToDevice), "cLm");
    check_cuda(cudaMemcpy(d_x, h_x.data(), tot_sq * 4, cudaMemcpyHostToDevice), "cx");
    check_cuda(cudaMemcpy(d_y, h_y.data(), tot_sq * 4, cudaMemcpyHostToDevice), "cy");
    check_cuda(cudaMemcpy(d_t, h_t.data(), tot_sq * 4, cudaMemcpyHostToDevice), "ct");
    check_cuda(cudaMemcpy(d_s2r, h_s2r.data(), batch * 4, cudaMemcpyHostToDevice), "cs2r");
    check_cuda(cudaMemcpy(d_r2s, h_r2s.data(), batch * 4, cudaMemcpyHostToDevice), "cr2s");
    check_cuda(cudaMemcpy(d_rng, h_rng.data(), batch * 4, cudaMemcpyHostToDevice), "crng");
    check_cuda(cudaMemcpy(d_irng, h_isl_rng.data(), num_islands * 4, cudaMemcpyHostToDevice), "cirng");
    check_cuda(cudaMemset(d_satt, 0, 8), "zsatt"); check_cuda(cudaMemset(d_sacc, 0, 8), "zsacc");
    check_cuda(cudaMemset(d_patt, 0, num_temps * 8), "zpatt"); check_cuda(cudaMemset(d_pacc, 0, num_temps * 8), "zpacc");
    check_cuda(cudaMemset(d_amv, 0, batch * 8), "zamv");

    auto t0 = std::chrono::steady_clock::now();
    ptsa_init_kernel<<<batch, BLOCK_SIZE>>>(
        batch, n, eff_side, pressure, d_L, d_Lm, d_x, d_y, d_t,
        d_H, d_E, d_ov, d_bL, d_bE, d_bov, d_bx, d_by, d_bt, d_hidx, d_hcnt
    );
    check_cuda(cudaGetLastError(), "init");

    // Adaptive ladder calibration every 40 rounds during first 200 rounds
    for (int rnd = 0; rnd < num_rounds; ++rnd) {
        ptsa_round_kernel<<<batch, BLOCK_SIZE>>>(
            batch, n, moves_per_round, eff_side, band_ang, pressure, L_slack,
            d_T, d_r2s, d_Lm, d_L, d_x, d_y, d_t, d_H, d_E, d_ov,
            d_bL, d_bE, d_bov, d_bx, d_by, d_bt, d_hidx, d_hcnt, d_rng, d_amv
        );
        if (num_temps > 1) {
            pt_exchange_kernel<<<num_islands, 1>>>(
                num_islands, num_temps, rnd & 1, d_T, d_H, d_s2r, d_r2s, d_irng, d_satt, d_sacc, d_patt, d_pacc
            );
            // Adapt temperature spacings targeting 35% swap acceptance across each rung!
            if (rnd > 0 && rnd <= 240 && (rnd % 40 == 0)) {
                check_cuda(cudaDeviceSynchronize(), "adapt sync");
                std::vector<unsigned long long> pa(num_temps), pc(num_temps);
                check_cuda(cudaMemcpy(pa.data(), d_patt, num_temps * 8, cudaMemcpyDeviceToHost), "cpa");
                check_cuda(cudaMemcpy(pc.data(), d_pacc, num_temps * 8, cudaMemcpyDeviceToHost), "cpc");
                std::vector<float> log_r(num_temps - 1);
                for (int r = 0; r + 1 < num_temps; ++r) {
                    float rate = (pa[r] > 0) ? (float)pc[r] / (float)pa[r] : 0.35f;
                    float cur_lr = logf(fmaxf(1.01f, h_T_slot[r + 1] / h_T_slot[r]));
                    // Too low swap -> shrink ratio; too high swap -> widen ratio
                    float mult = (rate < 0.25f) ? 0.72f : (rate > 0.50f ? 1.25f : 1.0f);
                    log_r[r] = fminf(0.80f, fmaxf(0.05f, cur_lr * mult));
                }
                for (int r = 1; r < num_temps; ++r) {
                    h_T_slot[r] = h_T_slot[r - 1] * expf(log_r[r - 1]);
                }
                check_cuda(cudaMemcpy(d_T, h_T_slot.data(), num_temps * 4, cudaMemcpyHostToDevice), "uT");
                check_cuda(cudaMemset(d_patt, 0, num_temps * 8), "rpa");
                check_cuda(cudaMemset(d_pacc, 0, num_temps * 8), "rpc");
            }
        }
    }
    check_cuda(cudaGetLastError(), "rounds");
    check_cuda(cudaDeviceSynchronize(), "sync");
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> h_bL(batch), h_bE(batch), h_bov(batch), h_bx(tot_sq), h_by(tot_sq), h_bt(tot_sq);
    unsigned long long h_sa = 0ull, h_sc = 0ull;
    std::vector<unsigned long long> h_amv(batch);
    check_cuda(cudaMemcpy(h_bL.data(), d_bL, batch * 4, cudaMemcpyDeviceToHost), "cbL");
    check_cuda(cudaMemcpy(h_bE.data(), d_bE, batch * 4, cudaMemcpyDeviceToHost), "cbE");
    check_cuda(cudaMemcpy(h_bov.data(), d_bov, batch * 4, cudaMemcpyDeviceToHost), "cbov");
    check_cuda(cudaMemcpy(h_bx.data(), d_bx, tot_sq * 4, cudaMemcpyDeviceToHost), "cbx");
    check_cuda(cudaMemcpy(h_by.data(), d_by, tot_sq * 4, cudaMemcpyDeviceToHost), "cby");
    check_cuda(cudaMemcpy(h_bt.data(), d_bt, tot_sq * 4, cudaMemcpyDeviceToHost), "cbt");
    check_cuda(cudaMemcpy(&h_sa, d_satt, 8, cudaMemcpyDeviceToHost), "csa");
    check_cuda(cudaMemcpy(&h_sc, d_sacc, 8, cudaMemcpyDeviceToHost), "csc");
    check_cuda(cudaMemcpy(h_amv.data(), d_amv, batch * 8, cudaMemcpyDeviceToHost), "camv");

    float min_ov = 1e30f, best_L = 1e30f;
    int feas = 0, near = 0, bad = 0;
    unsigned long long tot_acc = 0ull;
    for (int b = 0; b < batch; ++b) {
        tot_acc += h_amv[b];
        if (!std::isfinite(h_bL[b]) || !std::isfinite(h_bov[b]) || h_bov[b] > 1e8f) { bad++; continue; }
        if (h_bov[b] < min_ov) min_ov = h_bov[b];
        if (h_bov[b] < 1e-4f) { feas++; if (h_bL[b] < best_L) best_L = h_bL[b]; }
        if (h_bov[b] < 0.02f) near++;
    }
    double tot_mv = (double)batch * (double)num_rounds * (double)moves_per_round;
    printf(
        "PTSAv2 GPU=%s n=%d %dx%d rnd=%dx%d T=[%.2e..%.2e] dt=%.3fs (%.2f Mmv/s) mv_acc=%.1f%% swap_acc=%.1f%% min_ov=%.6f feas=%d near(<.02)=%d best_L=%.6f bad=%d\n",
        prop.name, n, num_islands, num_temps, num_rounds, moves_per_round, h_T_slot.front(), h_T_slot.back(),
        dt, (tot_mv / 1e6) / std::max(dt, 1e-6), 100.0 * (double)tot_acc / tot_mv,
        h_sa > 0 ? 100.0 * (double)h_sc / (double)h_sa : 0.0, min_ov, feas, near, feas > 0 ? best_L : -1.0f, bad
    );

    FILE* fout = fopen(argv[2], "wb");
    if (!fout) { perror("open out.bin"); return 1; }
    for (int b = 0; b < batch; ++b) {
        size_t off = (size_t)b * n;
        fwrite(&h_bL[b], 4, 1, fout); fwrite(&h_bE[b], 4, 1, fout); fwrite(&h_bov[b], 4, 1, fout);
        fwrite(h_bx.data() + off, 4, n, fout); fwrite(h_by.data() + off, 4, n, fout); fwrite(h_bt.data() + off, 4, n, fout);
    }
    fclose(fout);

    cudaFree(d_T); cudaFree(d_L); cudaFree(d_Lm); cudaFree(d_x); cudaFree(d_y); cudaFree(d_t);
    cudaFree(d_H); cudaFree(d_E); cudaFree(d_ov); cudaFree(d_bL); cudaFree(d_bE); cudaFree(d_bov);
    cudaFree(d_bx); cudaFree(d_by); cudaFree(d_bt); cudaFree(d_s2r); cudaFree(d_r2s);
    cudaFree(d_hidx); cudaFree(d_hcnt); cudaFree(d_rng); cudaFree(d_irng);
    cudaFree(d_satt); cudaFree(d_sacc); cudaFree(d_patt); cudaFree(d_pacc); cudaFree(d_amv);
    return 0;
}
