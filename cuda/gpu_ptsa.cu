// Blackwell sm_120 (RTX 5060 Ti) Parallel-Tempering Metropolis Simulated Annealing (PT-SA).
// Safety rule: ALWAYS pins to GPU 0 and aborts if device 0 is not an RTX 5060.
//
// Input binary format (seeds.bin):
//   int32 num_islands, int32 num_temps, int32 n, int32 num_rounds, int32 moves_per_round
//   float T_min, float T_max, float eff_side, float band_angle_rad, uint32 base_seed
//   For each replica b in [0, num_islands * num_temps):
//     float L_target
//     float x[n], y[n], theta[n]
//
// Output binary format (out.bin):
//   For each replica b in [0, num_islands * num_temps):
//     float L_target, float best_E, float best_max_ov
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
#define MAX_OWN 4
#define HOT_CAP 32
#define W_WALL 4.0f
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

    float p0 = dx * ci + dy * si;
    float o0 = limit - fabsf(p0);
    if (o0 <= 0.0f) return 0.0f;

    float p1 = -dx * si + dy * ci;
    float o1 = limit - fabsf(p1);
    if (o1 <= 0.0f) return 0.0f;

    float p2 = dx * cj + dy * sj;
    float o2 = limit - fabsf(p2);
    if (o2 <= 0.0f) return 0.0f;

    float p3 = -dx * sj + dy * cj;
    float o3 = limit - fabsf(p3);
    if (o3 <= 0.0f) return 0.0f;

    return fminf(fminf(o0, o1), fminf(o2, o3));
}

__device__ __forceinline__ float wall_e(float x, float y, float c, float s, float half_l, float hw) {
    float r = hw * (fabsf(c) + fabsf(s));
    float e = 0.0f;
    float v0 = r - x - half_l; if (v0 > 0.0f) e += v0 * v0;
    float v1 = x + r - half_l; if (v1 > 0.0f) e += v1 * v1;
    float v2 = r - y - half_l; if (v2 > 0.0f) e += v2 * v2;
    float v3 = y + r - half_l; if (v3 > 0.0f) e += v3 * v3;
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

// Warp-shuffle + shared memory block reductions (WAR-safe trailing __syncthreads).
__device__ __forceinline__ float block_sum_256(float val, float* red) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    unsigned mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(mask, val, off);
    }
    if (lane == 0) red[warp] = val;
    __syncthreads();
    float sum = 0.0f;
    if (warp == 0) {
        sum = (lane < (BLOCK_SIZE >> 5)) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sum += __shfl_down_sync(mask, sum, off);
        }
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
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down_sync(mask, val, off));
    }
    if (lane == 0) red[warp] = val;
    __syncthreads();
    float mx = 0.0f;
    if (warp == 0) {
        mx = (lane < (BLOCK_SIZE >> 5)) ? red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_down_sync(mask, mx, off));
        }
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    float res = red[0];
    __syncthreads();
    return res;
}

struct PropState {
    int type;   // 0=local, 1=orient snap/flip, 2=teleport, 3=pair swap
    int i, j;
    float ox, oy, ot, oc, os;
    float nx, ny, nt, nc, ns;
    float oxj, oyj, otj, ocj, osj;
    float nxj, nyj, ntj, ncj, nsj;
    int accepted;
};

__device__ void compute_exact_energy_and_hot(
    int n, int n_tiles, float half_l, float h, float hw, float max_d2,
    const float* sx, const float* sy, const float* sc, const float* ss,
    float* red, int* hot_idx, int* hot_cnt,
    float &out_E, float &out_max_ov
) {
    int tid = threadIdx.x;
    float loc_e_pair = 0.0f;
    float loc_e_wall = 0.0f;
    float loc_max_ov = 0.0f;

    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i >= n) break;
        float xi = sx[i], yi = sy[i], ci = sc[i], si = ss[i];
        float wi = wall_e(xi, yi, ci, si, half_l, hw);
        float wmv = wall_max_v(xi, yi, ci, si, half_l, hw);
        loc_e_wall += wi;
        loc_max_ov = fmaxf(loc_max_ov, wmv);

        float sq_ov_e = 0.0f;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float ov = pair_ov(xi, yi, ci, si, sx[j], sy[j], sc[j], ss[j], h, max_d2);
            if (ov > 0.0f) {
                float e2 = ov * ov;
                sq_ov_e += e2;
                loc_max_ov = fmaxf(loc_max_ov, ov);
                if (j > i) loc_e_pair += e2;
            }
        }
        if (sq_ov_e + wi > 1e-10f) {
            int pos = atomicAdd(hot_cnt, 1);
            if (pos < HOT_CAP) hot_idx[pos] = i;
        }
    }
    float total_E = block_sum_256(loc_e_pair + loc_e_wall, red);
    float total_max_ov = block_max_256(loc_max_ov, red);
    out_E = total_E;
    out_max_ov = total_max_ov;
}

__global__ void ptsa_init_kernel(
    int batch_size, int n, float eff_side,
    const float* __restrict__ d_L,
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_t,
    float* __restrict__ d_E,
    float* __restrict__ d_max_ov,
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

    float half_l = 0.5f * d_L[b];
    float h = 0.5f * eff_side;
    float hw = 0.5f * fminf(eff_side, 1.0f);
    float max_d2 = eff_side * eff_side * 2.04f;

    float E, max_ov;
    compute_exact_energy_and_hot(n, n_tiles, half_l, h, hw, max_d2, sx, sy, sc, ss, red, hot_idx, &hot_cnt, E, max_ov);

    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i < n) {
            d_best_x[base + i] = sx[i];
            d_best_y[base + i] = sy[i];
            d_best_t[base + i] = st[i];
        }
    }
    if (tid < HOT_CAP) {
        int cnt = min(hot_cnt, HOT_CAP);
        if (tid < cnt) d_hot_idx[b * HOT_CAP + tid] = hot_idx[tid];
    }
    if (tid == 0) {
        d_E[b] = E;
        d_max_ov[b] = max_ov;
        d_best_E[b] = E;
        d_best_max_ov[b] = max_ov;
        d_hot_cnt[b] = min(hot_cnt, HOT_CAP);
    }
}

__global__ void ptsa_round_kernel(
    int batch_size, int n, int moves_per_round,
    float eff_side, float band_angle_rad,
    const float* __restrict__ d_T_slot,
    const int* __restrict__ d_rep_to_slot,
    const float* __restrict__ d_L,
    float* __restrict__ d_x,
    float* __restrict__ d_y,
    float* __restrict__ d_t,
    float* __restrict__ d_E,
    float* __restrict__ d_max_ov,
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
    if (tid == 0) hot_cnt = min(d_hot_cnt[b], HOT_CAP);
    if (tid < HOT_CAP) hot_idx[tid] = d_hot_idx[b * HOT_CAP + tid];
    __syncthreads();

    float half_l = 0.5f * d_L[b];
    float inner_half = fmaxf(0.0f, half_l - 0.5f);
    float h = 0.5f * eff_side;
    float hw = 0.5f * fminf(eff_side, 1.0f);
    float max_d2 = eff_side * eff_side * 2.04f;

    int slot = d_rep_to_slot[b];
    float T = d_T_slot[slot];
    float inv_T = 1.0f / T;
    float sqT = sqrtf(T);
    float s_pos = fminf(0.35f, fmaxf(0.0004f, 0.0004f + 0.55f * sqT));
    float s_ang = fminf(0.50f, fmaxf(0.0008f, 0.0008f + 1.40f * sqT));

    uint32_t rng = 1u;
    unsigned long long local_acc = 0ull;
    if (tid == 0) rng = d_rng[b];

    for (int mv = 0; mv < moves_per_round; ++mv) {
        if (tid == 0) {
            float u = rng_uni(rng);
            if (u < 0.55f) {
                // Move 0: Local translate + rotate (25% micro-step for cold polishing)
                P.type = 0;
                int i = (int)(rng_step(rng) % (uint32_t)n);
                P.i = i;
                P.j = -1;
                P.ox = sx[i]; P.oy = sy[i]; P.ot = st[i]; P.oc = sc[i]; P.os = ss[i];
                float scale = (rng_uni(rng) < 0.25f) ? 0.12f : 1.0f;
                P.nx = reflect_box(P.ox + rng_sym(rng) * s_pos * scale, half_l);
                P.ny = reflect_box(P.oy + rng_sym(rng) * s_pos * scale, half_l);
                P.nt = wrap_pi4(P.ot + rng_sym(rng) * s_ang * scale);
                __sincosf(P.nt, &P.ns, &P.nc);
            } else if (u < 0.70f) {
                // Move 1: Orientation snap / flip (50% hot-targeted when overlaps exist)
                P.type = 1;
                int hc = hot_cnt;
                int i = (hc > 0 && rng_uni(rng) < 0.5f)
                    ? hot_idx[rng_step(rng) % (uint32_t)hc]
                    : (int)(rng_step(rng) % (uint32_t)n);
                P.i = i;
                P.j = -1;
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
            } else if (u < 0.85f) {
                // Move 2: Global teleport (uniform random i for exact detailed balance!)
                P.type = 2;
                int i = (int)(rng_step(rng) % (uint32_t)n);
                P.i = i;
                P.j = -1;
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
            } else {
                // Move 3: Pair swap (50% swap positions, 50% swap angles)
                P.type = (n >= 2) ? 3 : 0;
                int i = (int)(rng_step(rng) % (uint32_t)n);
                if (n >= 2) {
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
                    P.i = 0; P.j = -1;
                    P.ox = sx[0]; P.oy = sy[0]; P.ot = st[0]; P.oc = sc[0]; P.os = ss[0];
                    P.nx = P.ox; P.ny = P.oy; P.nt = wrap_pi4(P.ot + rng_sym(rng) * s_ang);
                    __sincosf(P.nt, &P.ns, &P.nc);
                }
            }
        }
        __syncthreads();

        int pi = P.i;
        int pj = P.j;
        float ox = P.ox, oy = P.oy, oc = P.oc, os = P.os;
        float nx = P.nx, ny = P.ny, nc = P.nc, ns = P.ns;

        float loc_dE = 0.0f;
        float loc_new_ei = 0.0f;
        if (P.type != 3) {
            for (int m = 0; m < n_tiles; ++m) {
                int k = tid + m * BLOCK_SIZE;
                if (k >= n || k == pi) continue;
                float xk = sx[k], yk = sy[k], ck = sc[k], sk = ss[k];
                float ov_old = pair_ov(ox, oy, oc, os, xk, yk, ck, sk, h, max_d2);
                float ov_new = pair_ov(nx, ny, nc, ns, xk, yk, ck, sk, h, max_d2);
                float en = ov_new * ov_new;
                loc_dE += en - ov_old * ov_old;
                loc_new_ei += en;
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
                float en_i = on_i * on_i;
                loc_dE += (en_i - oo_i * oo_i) + (on_j * on_j - oo_j * oo_j);
                loc_new_ei += en_i;
            }
        }

        float dE = block_sum_256(loc_dE, red);
        float new_ei_sum = 0.0f;
        if (P.type != 3) new_ei_sum = block_sum_256(loc_new_ei, red);

        if (tid == 0) {
            float w_old = wall_e(ox, oy, oc, os, half_l, hw);
            float w_new = wall_e(nx, ny, nc, ns, half_l, hw);
            dE += (w_new - w_old);
            if (P.type == 3) {
                float wj_old = wall_e(P.oxj, P.oyj, P.ocj, P.osj, half_l, hw);
                float wj_new = wall_e(P.nxj, P.nyj, P.ncj, P.nsj, half_l, hw);
                float pij_old = pair_ov(ox, oy, oc, os, P.oxj, P.oyj, P.ocj, P.osj, h, max_d2);
                float pij_new = pair_ov(nx, ny, nc, ns, P.nxj, P.nyj, P.ncj, P.nsj, h, max_d2);
                dE += (wj_new - wj_old) + (pij_new * pij_new - pij_old * pij_old);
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
                } else if (new_ei_sum + w_new > 1e-7f) {
                    if (hot_cnt < HOT_CAP) {
                        hot_idx[hot_cnt++] = pi;
                    } else {
                        hot_idx[rng_step(rng) % HOT_CAP] = pi;
                    }
                }
                local_acc++;
            }
        }
        __syncthreads();
    }

    // Exact end-of-round energy & max overlap sync + refresh hot_idx
    if (tid == 0) hot_cnt = 0;
    __syncthreads();
    float E_exact, max_ov_exact;
    compute_exact_energy_and_hot(
        n, n_tiles, half_l, h, hw, max_d2, sx, sy, sc, ss, red, hot_idx, &hot_cnt, E_exact, max_ov_exact
    );

    bool is_best = (E_exact < d_best_E[b]) || (E_exact == 0.0f && d_best_E[b] == 0.0f && max_ov_exact < d_best_max_ov[b]);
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
    if (tid < HOT_CAP) {
        int cnt = min(hot_cnt, HOT_CAP);
        if (tid < cnt) d_hot_idx[b * HOT_CAP + tid] = hot_idx[tid];
    }
    if (tid == 0) {
        d_E[b] = E_exact;
        d_max_ov[b] = max_ov_exact;
        if (is_best) {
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
    const float* __restrict__ d_E,
    int* __restrict__ d_slot_to_rep,
    int* __restrict__ d_rep_to_slot,
    uint32_t* __restrict__ d_isl_rng,
    unsigned long long* __restrict__ d_swap_att,
    unsigned long long* __restrict__ d_swap_acc
) {
    int isl = blockIdx.x;
    if (isl >= num_islands || threadIdx.x != 0) return;

    uint32_t rng = d_isl_rng[isl];
    unsigned long long att = 0ull, acc = 0ull;
    int off = isl * num_temps;

    for (int r = parity; r + 1 < num_temps; r += 2) {
        int b0 = d_slot_to_rep[off + r];
        int b1 = d_slot_to_rep[off + r + 1];
        float E0 = d_E[b0];
        float E1 = d_E[b1];
        float dBeta = (1.0f / d_T_slot[r]) - (1.0f / d_T_slot[r + 1]);
        float delta = dBeta * (E0 - E1);
        att++;
        bool do_swap = (delta >= 0.0f);
        if (!do_swap && delta > -40.0f) {
            if (rng_uni(rng) < __expf(delta)) do_swap = true;
        }
        if (do_swap) {
            d_slot_to_rep[off + r] = b1;
            d_slot_to_rep[off + r + 1] = b0;
            d_rep_to_slot[b0] = r + 1;
            d_rep_to_slot[b1] = r;
            acc++;
        }
    }
    d_isl_rng[isl] = rng;
    atomicAdd(d_swap_att, att);
    atomicAdd(d_swap_acc, acc);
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

    int32_t num_islands = 0, num_temps = 0, n = 0, num_rounds = 0, moves_per_round = 0;
    float T_min = 0.0f, T_max = 0.0f, eff_side = 1.00015f, band_angle_rad = 0.4f;
    uint32_t base_seed = 0u;
    if (fread(&num_islands, 4, 1, fin) != 1 ||
        fread(&num_temps, 4, 1, fin) != 1 ||
        fread(&n, 4, 1, fin) != 1 ||
        fread(&num_rounds, 4, 1, fin) != 1 ||
        fread(&moves_per_round, 4, 1, fin) != 1 ||
        fread(&T_min, 4, 1, fin) != 1 ||
        fread(&T_max, 4, 1, fin) != 1 ||
        fread(&eff_side, 4, 1, fin) != 1 ||
        fread(&band_angle_rad, 4, 1, fin) != 1 ||
        fread(&base_seed, 4, 1, fin) != 1) {
        fprintf(stderr, "Bad seeds.bin header\n");
        return 1;
    }

    int batch_size = num_islands * num_temps;
    if (num_islands <= 0 || num_temps <= 0 || n <= 0 || n > MAX_N || num_rounds <= 0 || moves_per_round <= 0 || T_min <= 0.0f || T_max < T_min) {
        fprintf(stderr, "Invalid dims: islands=%d temps=%d n=%d rounds=%d mpr=%d T=[%g,%g]\n",
                num_islands, num_temps, n, num_rounds, moves_per_round, T_min, T_max);
        return 1;
    }

    size_t total_sq = (size_t)batch_size * (size_t)n;
    std::vector<float> h_L(batch_size), h_x(total_sq), h_y(total_sq), h_t(total_sq);
    for (int b = 0; b < batch_size; ++b) {
        size_t off = (size_t)b * n;
        if (fread(&h_L[b], 4, 1, fin) != 1 ||
            fread(h_x.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_y.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_t.data() + off, 4, n, fin) != (size_t)n) {
            fprintf(stderr, "Short read at replica %d\n", b);
            return 1;
        }
    }
    fclose(fin);

    // Geometric temperature ladder
    std::vector<float> h_T_slot(num_temps);
    for (int r = 0; r < num_temps; ++r) {
        if (num_temps == 1) h_T_slot[r] = T_min;
        else h_T_slot[r] = T_min * powf(T_max / T_min, (float)r / (float)(num_temps - 1));
    }
    std::vector<int> h_slot_to_rep(batch_size), h_rep_to_slot(batch_size);
    std::vector<uint32_t> h_rng(batch_size), h_isl_rng(num_islands);
    for (int isl = 0; isl < num_islands; ++isl) {
        uint32_t s = (base_seed ^ ((uint32_t)(isl + 1) * 0x9E3779B9u) ^ 0x85EBCA6Bu);
        s = (s ^ 61u) ^ (s >> 16); s *= 9u; s ^= s >> 4; s *= 0x27d4eb2du; s ^= s >> 15;
        h_isl_rng[isl] = s ? s : 1234567u;
        for (int r = 0; r < num_temps; ++r) {
            int b = isl * num_temps + r;
            h_slot_to_rep[b] = b;
            h_rep_to_slot[b] = r;
            uint32_t rs = (base_seed ^ ((uint32_t)(b + 1) * 0x85EBCA6Bu) ^ 0xC2B2AE35u);
            rs = (rs ^ 61u) ^ (rs >> 16); rs *= 9u; rs ^= rs >> 4; rs *= 0x27d4eb2du; rs ^= rs >> 15;
            h_rng[b] = rs ? rs : (uint32_t)(b + 7919);
        }
    }

    float *d_T_slot, *d_L, *d_x, *d_y, *d_t, *d_E, *d_max_ov;
    float *d_best_E, *d_best_max_ov, *d_best_x, *d_best_y, *d_best_t;
    int *d_slot_to_rep, *d_rep_to_slot, *d_hot_idx, *d_hot_cnt;
    uint32_t *d_rng, *d_isl_rng;
    unsigned long long *d_swap_att, *d_swap_acc, *d_acc_moves;

    check_cuda(cudaMalloc(&d_T_slot, num_temps * 4), "malloc T_slot");
    check_cuda(cudaMalloc(&d_L, batch_size * 4), "malloc L");
    check_cuda(cudaMalloc(&d_x, total_sq * 4), "malloc x");
    check_cuda(cudaMalloc(&d_y, total_sq * 4), "malloc y");
    check_cuda(cudaMalloc(&d_t, total_sq * 4), "malloc t");
    check_cuda(cudaMalloc(&d_E, batch_size * 4), "malloc E");
    check_cuda(cudaMalloc(&d_max_ov, batch_size * 4), "malloc max_ov");
    check_cuda(cudaMalloc(&d_best_E, batch_size * 4), "malloc best_E");
    check_cuda(cudaMalloc(&d_best_max_ov, batch_size * 4), "malloc best_max_ov");
    check_cuda(cudaMalloc(&d_best_x, total_sq * 4), "malloc best_x");
    check_cuda(cudaMalloc(&d_best_y, total_sq * 4), "malloc best_y");
    check_cuda(cudaMalloc(&d_best_t, total_sq * 4), "malloc best_t");
    check_cuda(cudaMalloc(&d_slot_to_rep, batch_size * 4), "malloc s2r");
    check_cuda(cudaMalloc(&d_rep_to_slot, batch_size * 4), "malloc r2s");
    check_cuda(cudaMalloc(&d_hot_idx, (size_t)batch_size * HOT_CAP * 4), "malloc hot_idx");
    check_cuda(cudaMalloc(&d_hot_cnt, batch_size * 4), "malloc hot_cnt");
    check_cuda(cudaMalloc(&d_rng, batch_size * 4), "malloc rng");
    check_cuda(cudaMalloc(&d_isl_rng, num_islands * 4), "malloc isl_rng");
    check_cuda(cudaMalloc(&d_swap_att, 8), "malloc swap_att");
    check_cuda(cudaMalloc(&d_swap_acc, 8), "malloc swap_acc");
    check_cuda(cudaMalloc(&d_acc_moves, batch_size * 8), "malloc acc_moves");

    check_cuda(cudaMemcpy(d_T_slot, h_T_slot.data(), num_temps * 4, cudaMemcpyHostToDevice), "cpy T_slot");
    check_cuda(cudaMemcpy(d_L, h_L.data(), batch_size * 4, cudaMemcpyHostToDevice), "cpy L");
    check_cuda(cudaMemcpy(d_x, h_x.data(), total_sq * 4, cudaMemcpyHostToDevice), "cpy x");
    check_cuda(cudaMemcpy(d_y, h_y.data(), total_sq * 4, cudaMemcpyHostToDevice), "cpy y");
    check_cuda(cudaMemcpy(d_t, h_t.data(), total_sq * 4, cudaMemcpyHostToDevice), "cpy t");
    check_cuda(cudaMemcpy(d_slot_to_rep, h_slot_to_rep.data(), batch_size * 4, cudaMemcpyHostToDevice), "cpy s2r");
    check_cuda(cudaMemcpy(d_rep_to_slot, h_rep_to_slot.data(), batch_size * 4, cudaMemcpyHostToDevice), "cpy r2s");
    check_cuda(cudaMemcpy(d_rng, h_rng.data(), batch_size * 4, cudaMemcpyHostToDevice), "cpy rng");
    check_cuda(cudaMemcpy(d_isl_rng, h_isl_rng.data(), num_islands * 4, cudaMemcpyHostToDevice), "cpy isl_rng");
    check_cuda(cudaMemset(d_swap_att, 0, 8), "zero swap_att");
    check_cuda(cudaMemset(d_swap_acc, 0, 8), "zero swap_acc");
    check_cuda(cudaMemset(d_acc_moves, 0, batch_size * 8), "zero acc_moves");

    auto t0 = std::chrono::steady_clock::now();
    ptsa_init_kernel<<<batch_size, BLOCK_SIZE>>>(
        batch_size, n, eff_side, d_L, d_x, d_y, d_t,
        d_E, d_max_ov, d_best_E, d_best_max_ov, d_best_x, d_best_y, d_best_t,
        d_hot_idx, d_hot_cnt
    );
    check_cuda(cudaGetLastError(), "init launch");

    for (int rnd = 0; rnd < num_rounds; ++rnd) {
        ptsa_round_kernel<<<batch_size, BLOCK_SIZE>>>(
            batch_size, n, moves_per_round, eff_side, band_angle_rad,
            d_T_slot, d_rep_to_slot, d_L, d_x, d_y, d_t,
            d_E, d_max_ov, d_best_E, d_best_max_ov, d_best_x, d_best_y, d_best_t,
            d_hot_idx, d_hot_cnt, d_rng, d_acc_moves
        );
        if (num_temps > 1) {
            pt_exchange_kernel<<<num_islands, 1>>>(
                num_islands, num_temps, rnd & 1, d_T_slot, d_E,
                d_slot_to_rep, d_rep_to_slot, d_isl_rng, d_swap_att, d_swap_acc
            );
        }
    }
    check_cuda(cudaGetLastError(), "round/exchange launch");
    check_cuda(cudaDeviceSynchronize(), "kernel sync");
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> h_bE(batch_size), h_bov(batch_size);
    std::vector<float> h_bx(total_sq), h_by(total_sq), h_bt(total_sq);
    unsigned long long h_swap_att = 0ull, h_swap_acc = 0ull;
    std::vector<unsigned long long> h_acc_moves(batch_size);

    check_cuda(cudaMemcpy(h_bE.data(), d_best_E, batch_size * 4, cudaMemcpyDeviceToHost), "cpy best_E");
    check_cuda(cudaMemcpy(h_bov.data(), d_best_max_ov, batch_size * 4, cudaMemcpyDeviceToHost), "cpy best_ov");
    check_cuda(cudaMemcpy(h_bx.data(), d_best_x, total_sq * 4, cudaMemcpyDeviceToHost), "cpy best_x");
    check_cuda(cudaMemcpy(h_by.data(), d_best_y, total_sq * 4, cudaMemcpyDeviceToHost), "cpy best_y");
    check_cuda(cudaMemcpy(h_bt.data(), d_best_t, total_sq * 4, cudaMemcpyDeviceToHost), "cpy best_t");
    check_cuda(cudaMemcpy(&h_swap_att, d_swap_att, 8, cudaMemcpyDeviceToHost), "cpy swap_att");
    check_cuda(cudaMemcpy(&h_swap_acc, d_swap_acc, 8, cudaMemcpyDeviceToHost), "cpy swap_acc");
    check_cuda(cudaMemcpy(h_acc_moves.data(), d_acc_moves, batch_size * 8, cudaMemcpyDeviceToHost), "cpy acc_moves");

    float min_E = 1e30f, min_ov = 1e30f;
    int feas = 0, near = 0, bad = 0;
    unsigned long long total_acc = 0ull;
    for (int b = 0; b < batch_size; ++b) {
        total_acc += h_acc_moves[b];
        if (!std::isfinite(h_bE[b]) || !std::isfinite(h_bov[b]) || h_bov[b] > 1e8f) {
            bad++;
            continue;
        }
        if (h_bE[b] < min_E) min_E = h_bE[b];
        if (h_bov[b] < min_ov) min_ov = h_bov[b];
        if (h_bov[b] < 1e-4f) feas++;
        if (h_bov[b] < 0.02f) near++;
    }
    double total_moves = (double)batch_size * (double)num_rounds * (double)moves_per_round;
    double swap_pct = (h_swap_att > 0) ? (100.0 * (double)h_swap_acc / (double)h_swap_att) : 0.0;
    double mv_pct = (total_moves > 0) ? (100.0 * (double)total_acc / total_moves) : 0.0;
    printf(
        "PTSA GPU=%s n=%d islands=%d temps=%d rounds=%dx%d dt=%.3fs (%.2f Mmoves/s) mv_acc=%.1f%% swap_acc=%.1f%% min_E=%.3e min_ov=%.6f feas(<1e-4)=%d near(<0.02)=%d bad=%d\n",
        prop.name, n, num_islands, num_temps, num_rounds, moves_per_round,
        dt, (total_moves / 1e6) / std::max(dt, 1e-6),
        mv_pct, swap_pct, min_E, min_ov, feas, near, bad
    );

    FILE* fout = fopen(argv[2], "wb");
    if (!fout) { perror("open out.bin"); return 1; }
    for (int b = 0; b < batch_size; ++b) {
        size_t off = (size_t)b * n;
        fwrite(&h_L[b], 4, 1, fout);
        fwrite(&h_bE[b], 4, 1, fout);
        fwrite(&h_bov[b], 4, 1, fout);
        fwrite(h_bx.data() + off, 4, n, fout);
        fwrite(h_by.data() + off, 4, n, fout);
        fwrite(h_bt.data() + off, 4, n, fout);
    }
    fclose(fout);

    cudaFree(d_T_slot); cudaFree(d_L); cudaFree(d_x); cudaFree(d_y); cudaFree(d_t);
    cudaFree(d_E); cudaFree(d_max_ov); cudaFree(d_best_E); cudaFree(d_best_max_ov);
    cudaFree(d_best_x); cudaFree(d_best_y); cudaFree(d_best_t);
    cudaFree(d_slot_to_rep); cudaFree(d_rep_to_slot);
    cudaFree(d_hot_idx); cudaFree(d_hot_cnt);
    cudaFree(d_rng); cudaFree(d_isl_rng);
    cudaFree(d_swap_att); cudaFree(d_swap_acc); cudaFree(d_acc_moves);
    return 0;
}
