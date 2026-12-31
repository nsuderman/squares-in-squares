#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>
#include <string>

static constexpr int MAX_N = 1024;
static constexpr int BLOCK_THREADS = 128;
static constexpr int MAX_CLUSTER = 12;
static constexpr int SEED_MAGIC = 0x53454544;
static constexpr float PI_F = 3.14159265358979323846f;
static constexpr float HALF_PI_F = 1.57079632679489661923f;
static constexpr float QRTR_PI_F = 0.78539816339744830962f;

struct SeedMetaHost {
    float theta1;
    float theta2;
    char tag[32];
};

struct ExportCand {
    int n;
    double L_est;
    double max_ov;
    double energy;
    std::string source;
    std::vector<float> x, y, a;
};

__device__ __host__ __forceinline__ float wrap_pi4(float a) {
    float k = floorf((a + QRTR_PI_F) / HALF_PI_F);
    float r = a - HALF_PI_F * k;
    if (r <= -QRTR_PI_F) r += HALF_PI_F;
    return r;
}

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    uint64_t x = s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    s = x;
    return x;
}

__device__ __forceinline__ float rand_u01(uint64_t &s) {
    return (float)(xorshift64(s) >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float rand_sym(uint64_t &s) {
    return rand_u01(s) * 2.0f - 1.0f;
}

__device__ __forceinline__ float sat_ov_dev(
    float x1, float y1, float c1, float s1,
    float x2, float y2, float c2, float s2,
    float side
) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float max_d2 = 2.0f * side * side;
    if (dx * dx + dy * dy >= max_d2) return 0.0f;
    float cc = fabsf(c1 * c2 + s1 * s2);
    float cs = fabsf(-c1 * s2 + s1 * c2);
    float ext = 0.5f * side * (1.0f + cc + cs);
    float d1 = fabsf(dx * c1 + dy * s1);
    if (d1 >= ext) return 0.0f;
    float d2 = fabsf(-dx * s1 + dy * c1);
    if (d2 >= ext) return 0.0f;
    float d3 = fabsf(dx * c2 + dy * s2);
    if (d3 >= ext) return 0.0f;
    float d4 = fabsf(-dx * s2 + dy * c2);
    if (d4 >= ext) return 0.0f;
    float m1 = fminf(ext - d1, ext - d2);
    float m2 = fminf(ext - d3, ext - d4);
    return fminf(m1, m2);
}

__device__ __forceinline__ float wall_e_dev(float x, float y, float c, float s, float L, float side) {
    float r = 0.5f * side * (fabsf(c) + fabsf(s));
    float vl = fmaxf(0.0f, r - x);
    float vr = fmaxf(0.0f, x + r - L);
    float vb = fmaxf(0.0f, r - y);
    float vt = fmaxf(0.0f, y + r - L);
    return 4.0f * (vl * vl + vr * vr + vb * vb + vt * vt);
}

__device__ __forceinline__ float wall_max_dev(float x, float y, float c, float s, float L, float side) {
    float r = 0.5f * side * (fabsf(c) + fabsf(s));
    float vl = fmaxf(0.0f, r - x);
    float vr = fmaxf(0.0f, x + r - L);
    float vb = fmaxf(0.0f, r - y);
    float vt = fmaxf(0.0f, y + r - L);
    return fmaxf(fmaxf(vl, vr), fmaxf(vb, vt));
}

__device__ __forceinline__ float block_reduce_sum(float val, float *s_red) {
    int tid = threadIdx.x;
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) s_red[wid] = val;
    __syncthreads();
    val = (tid < (BLOCK_THREADS >> 5)) ? s_red[tid] : 0.0f;
    if (wid == 0) {
        for (int off = (BLOCK_THREADS >> 6); off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);
        if (lane == 0) s_red[0] = val;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ float block_reduce_max(float val, float *s_red) {
    int tid = threadIdx.x;
    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffff, val, off));
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) s_red[wid] = val;
    __syncthreads();
    val = (tid < (BLOCK_THREADS >> 5)) ? s_red[tid] : 0.0f;
    if (wid == 0) {
        for (int off = (BLOCK_THREADS >> 6); off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffff, val, off));
        if (lane == 0) s_red[0] = val;
    }
    __syncthreads();
    return s_red[0];
}

__device__ void recompute_all_energy(
    int n, float L, float side,
    const float *sx, const float *sy, const float *sc, const float *ss,
    float *sq_e, float *s_red, float &s_E, float &s_max_ov, float &s_max_wall
) {
    int tid = threadIdx.x;
    float local_sum = 0.0f;
    float local_mov = 0.0f;
    float local_mwall = 0.0f;
    for (int i = tid; i < n; i += BLOCK_THREADS) {
        float xi = sx[i], yi = sy[i], ci = sc[i], si = ss[i];
        float we = wall_e_dev(xi, yi, ci, si, L, side);
        float wm = wall_max_dev(xi, yi, ci, si, L, side);
        if (wm > local_mwall) local_mwall = wm;
        float ei = we;
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float ov = sat_ov_dev(xi, yi, ci, si, sx[j], sy[j], sc[j], ss[j], side);
            if (ov > 0.0f) {
                ei += ov * ov;
                if (ov > local_mov) local_mov = ov;
            }
        }
        sq_e[i] = ei;
        local_sum += 0.5f * (ei + we);
    }
    float total_e = block_reduce_sum(local_sum, s_red);
    float max_ov = block_reduce_max(local_mov, s_red);
    float max_w = block_reduce_max(local_mwall, s_red);
    if (tid == 0) {
        s_E = total_e;
        s_max_ov = max_ov;
        s_max_wall = max_w;
    }
    __syncthreads();
}

__device__ __forceinline__ int pick_stressed(int n, const float *sq_e, uint64_t &rng) {
    int best_i = (int)(xorshift64(rng) % (uint64_t)n);
    float best_e = sq_e[best_i];
    for (int t = 0; t < 7; ++t) {
        int cand = (int)(xorshift64(rng) % (uint64_t)n);
        float ce = sq_e[cand];
        if (ce > best_e) {
            best_e = ce;
            best_i = cand;
        }
    }
    return best_i;
}

__global__ void ptsa_chunk_kernel(
    int n,
    int moves_per_block,
    float side,
    float *d_x, float *d_y, float *d_a,
    const float *d_th1, const float *d_th2,
    const float *d_L,
    const float *d_temp,
    float *d_step_p, float *d_step_a,
    uint64_t *d_rng,
    float *d_E, float *d_max_ov, float *d_max_wall,
    unsigned long long *d_stats_tried,   // [5]
    unsigned long long *d_stats_acc,     // [5]
    int zero_t_mode
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int base = b * n;

    __shared__ float sx[MAX_N], sy[MAX_N], sa[MAX_N], sc[MAX_N], ss[MAX_N], sq_e[MAX_N];
    __shared__ float s_red[8];
    __shared__ int s_cl[MAX_CLUSTER];
    // Also remove unused var warnings in cuda
    __shared__ float s_cl_ox[MAX_CLUSTER], s_cl_oy[MAX_CLUSTER];
    __shared__ float s_cl_oc[MAX_CLUSTER], s_cl_os[MAX_CLUSTER];
    __shared__ float s_cl_nx[MAX_CLUSTER], s_cl_ny[MAX_CLUSTER], s_cl_na[MAX_CLUSTER];
    __shared__ float s_cl_nc[MAX_CLUSTER], s_cl_ns[MAX_CLUSTER];

    __shared__ uint64_t s_rng;
    __shared__ float s_E, s_max_ov, s_max_wall;
    __shared__ int s_kind, s_i, s_j, s_cl_n, s_accept, s_acc_total, s_since_resync;
    __shared__ float s_nx, s_ny, s_na, s_nc, s_ns, s_ox, s_oy, s_oa, s_oc, s_os;
    __shared__ float s_nx2, s_ny2, s_na2, s_nc2, s_ns2, s_ox2, s_oy2, s_oa2, s_oc2, s_os2;
    __shared__ float s_we_old, s_we_new, s_we_old2, s_we_new2, s_new_ei, s_new_ej;
    __shared__ unsigned long long s_lt[5], s_la[5];

    float L = d_L[b];
    float T = zero_t_mode ? 1e-9f : d_temp[b];
    float inv_T = 1.0f / fmaxf(T, 1e-12f);
    float step_p = zero_t_mode ? 0.008f : d_step_p[b];
    float step_a = zero_t_mode ? 0.006f : d_step_a[b];
    float th1 = d_th1[b];
    float th2 = d_th2[b];

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        float x = d_x[base + i];
        float y = d_y[base + i];
        float a = wrap_pi4(d_a[base + i]);
        sx[i] = x;
        sy[i] = y;
        sa[i] = a;
        __sincosf(a, &ss[i], &sc[i]);
    }
    if (tid == 0) {
        s_rng = d_rng[b];
        s_acc_total = 0;
        s_since_resync = 0;
        for (int k = 0; k < 5; ++k) { s_lt[k] = 0; s_la[k] = 0; }
    }
    __syncthreads();

    recompute_all_energy(n, L, side, sx, sy, sc, ss, sq_e, s_red, s_E, s_max_ov, s_max_wall);

    int chunk_acc = 0;
    for (int mv = 0; mv < moves_per_block; ++mv) {
        if (tid == 0) {
            int p_kind = (int)(xorshift64(s_rng) % 100ULL);
            int kind;
            if (zero_t_mode) {
                kind = (p_kind < 75) ? 0 : (p_kind < 90 ? 1 : 3);
            } else {
                if (p_kind < 45) kind = 0;
                else if (p_kind < 70) kind = 1;
                else if (p_kind < 82) kind = 2;
                else if (p_kind < 92) kind = 3;
                else kind = 4;
            }
            s_kind = kind;
            s_lt[kind]++;
            s_accept = 0;

            if (kind <= 2) {
                int idx = (kind == 1)
                    ? (int)(xorshift64(s_rng) % (uint64_t)n)
                    : pick_stressed(n, sq_e, s_rng);
                s_i = idx;
                s_ox = sx[idx]; s_oy = sy[idx]; s_oa = sa[idx]; s_oc = sc[idx]; s_os = ss[idx];
                if (kind == 2) {
                    int choice = (int)(xorshift64(s_rng) % 7ULL);
                    float na = 0.0f;
                    if (choice == 1) na = th1;
                    else if (choice == 2) na = -th1;
                    else if (choice == 3) na = th2;
                    else if (choice == 4) na = -th2;
                    else if (choice == 5) na = QRTR_PI_F;
                    else if (choice == 6) na = -QRTR_PI_F;
                    s_na = wrap_pi4(na);
                    s_nx = s_ox + rand_sym(s_rng) * 0.18f;
                    s_ny = s_oy + rand_sym(s_rng) * 0.18f;
                } else {
                    float sp = (kind == 0 && zero_t_mode && mv > moves_per_block / 2) ? (step_p * 0.25f) : step_p;
                    float sa_step = (kind == 0 && zero_t_mode && mv > moves_per_block / 2) ? (step_a * 0.25f) : step_a;
                    s_nx = s_ox + rand_sym(s_rng) * sp;
                    s_ny = s_oy + rand_sym(s_rng) * sp;
                    s_na = wrap_pi4(s_oa + rand_sym(s_rng) * sa_step);
                }
                __sincosf(s_na, &s_ns, &s_nc);
                float r_new = 0.5f * side * (fabsf(s_nc) + fabsf(s_ns));
                s_nx = fminf(fmaxf(s_nx, r_new - 0.05f), L - r_new + 0.05f);
                s_ny = fminf(fmaxf(s_ny, r_new - 0.05f), L - r_new + 0.05f);
                s_we_old = wall_e_dev(s_ox, s_oy, s_oc, s_os, L, side);
                s_we_new = wall_e_dev(s_nx, s_ny, s_nc, s_ns, L, side);
            } else if (kind == 3) {
                int i = pick_stressed(n, sq_e, s_rng);
                float xi = sx[i], yi = sy[i];
                int j = -1;
                for (int tr = 0; tr < 24; ++tr) {
                    int cand = (int)(xorshift64(s_rng) % (uint64_t)n);
                    if (cand == i) continue;
                    float dx = sx[cand] - xi, dy = sy[cand] - yi;
                    if (dx * dx + dy * dy < 2.75f) { j = cand; break; }
                }
                s_i = i;
                s_j = j;
                if (j >= 0) {
                    s_ox = sx[i]; s_oy = sy[i]; s_oa = sa[i]; s_oc = sc[i]; s_os = ss[i];
                    s_ox2 = sx[j]; s_oy2 = sy[j]; s_oa2 = sa[j]; s_oc2 = sc[j]; s_os2 = ss[j];
                    if ((xorshift64(s_rng) & 1ULL) == 0ULL) {
                        // Opposite push
                        float dx = rand_sym(s_rng) * step_p * 0.85f;
                        float dy = rand_sym(s_rng) * step_p * 0.85f;
                        s_nx = s_ox + dx; s_ny = s_oy + dy; s_na = s_oa;
                        s_nx2 = s_ox2 - dx; s_ny2 = s_oy2 - dy; s_na2 = s_oa2;
                    } else {
                        // Swap angles + tiny jitter
                        s_nx = s_ox + rand_sym(s_rng) * step_p * 0.4f;
                        s_ny = s_oy + rand_sym(s_rng) * step_p * 0.4f;
                        s_na = s_oa2;
                        s_nx2 = s_ox2 + rand_sym(s_rng) * step_p * 0.4f;
                        s_ny2 = s_oy2 + rand_sym(s_rng) * step_p * 0.4f;
                        s_na2 = s_oa;
                    }
                    __sincosf(s_na, &s_ns, &s_nc);
                    __sincosf(s_na2, &s_ns2, &s_nc2);
                    float r1 = 0.5f * side * (fabsf(s_nc) + fabsf(s_ns));
                    float r2 = 0.5f * side * (fabsf(s_nc2) + fabsf(s_ns2));
                    s_nx = fminf(fmaxf(s_nx, r1 - 0.05f), L - r1 + 0.05f);
                    s_ny = fminf(fmaxf(s_ny, r1 - 0.05f), L - r1 + 0.05f);
                    s_nx2 = fminf(fmaxf(s_nx2, r2 - 0.05f), L - r2 + 0.05f);
                    s_ny2 = fminf(fmaxf(s_ny2, r2 - 0.05f), L - r2 + 0.05f);
                    s_we_old = wall_e_dev(s_ox, s_oy, s_oc, s_os, L, side);
                    s_we_new = wall_e_dev(s_nx, s_ny, s_nc, s_ns, L, side);
                    s_we_old2 = wall_e_dev(s_ox2, s_oy2, s_oc2, s_os2, L, side);
                    s_we_new2 = wall_e_dev(s_nx2, s_ny2, s_nc2, s_ns2, L, side);
                }
            } else {
                // Collective mini-lane slide (up to MAX_CLUSTER nearby same-angle squares)
                int i = pick_stressed(n, sq_e, s_rng);
                float xi = sx[i], yi = sy[i], ai = sa[i];
                s_cl[0] = i;
                int cnt = 1;
                for (int tr = 0; tr < 48 && cnt < MAX_CLUSTER; ++tr) {
                    int cand = (int)(xorshift64(s_rng) % (uint64_t)n);
                    float dx = sx[cand] - xi, dy = sy[cand] - yi;
                    if (dx * dx + dy * dy > 16.0f) continue;
                    if (fabsf(wrap_pi4(sa[cand] - ai)) > 0.12f) continue;
                    bool dup = false;
                    for (int m = 0; m < cnt; ++m) if (s_cl[m] == cand) { dup = true; break; }
                    if (!dup) s_cl[cnt++] = cand;
                }
                s_cl_n = cnt;
                float dx = rand_sym(s_rng) * step_p * 0.7f;
                float dy = rand_sym(s_rng) * step_p * 0.7f;
                float da = rand_sym(s_rng) * step_a * 0.25f;
                float ds, dc;
                __sincosf(da, &ds, &dc);
                for (int m = 0; m < cnt; ++m) {
                    int idx = s_cl[m];
                    s_cl_ox[m] = sx[idx]; s_cl_oy[m] = sy[idx];
                    s_cl_oc[m] = sc[idx]; s_cl_os[m] = ss[idx];
                    float rx = sx[idx] - xi, ry = sy[idx] - yi;
                    float nx = xi + (rx * dc - ry * ds) + dx;
                    float ny = yi + (rx * ds + ry * dc) + dy;
                    float na = wrap_pi4(sa[idx] + da);
                    float nc, ns;
                    __sincosf(na, &ns, &nc);
                    s_cl_nx[m] = nx; s_cl_ny[m] = ny; s_cl_na[m] = na;
                    s_cl_nc[m] = nc; s_cl_ns[m] = ns;
                }
            }
        }
        __syncthreads();

        int kind = s_kind;
        if (kind <= 2) {
            int i = s_i;
            float ox = s_ox, oy = s_oy, oc = s_oc, os = s_os;
            float nx = s_nx, ny = s_ny, nc = s_nc, ns = s_ns;
            float ldE = 0.0f;
            float l_new_ei = 0.0f;
            for (int j = tid; j < n; j += BLOCK_THREADS) {
                if (j == i) continue;
                float xj = sx[j], yj = sy[j], cj = sc[j], sj = ss[j];
                float ov_o = sat_ov_dev(ox, oy, oc, os, xj, yj, cj, sj, side);
                float ov_n = sat_ov_dev(nx, ny, nc, ns, xj, yj, cj, sj, side);
                float n2 = ov_n * ov_n;
                l_new_ei += n2;
                ldE += (n2 - ov_o * ov_o);
            }
            float dE_pair = block_reduce_sum(ldE, s_red);
            float new_ei_pair = block_reduce_sum(l_new_ei, s_red);
            if (tid == 0) {
                float dE = dE_pair + (s_we_new - s_we_old);
                bool acc = (dE <= 0.0f);
                if (!acc && !zero_t_mode) {
                    float arg = -dE * inv_T;
                    if (arg > -20.0f && rand_u01(s_rng) < __expf(arg)) acc = true;
                }
                if (acc) {
                    s_accept = 1;
                    s_E = fmaxf(0.0f, s_E + dE);
                    s_new_ei = new_ei_pair + s_we_new;
                    sx[i] = nx; sy[i] = ny; sa[i] = s_na; sc[i] = nc; ss[i] = ns;
                    s_la[kind]++;
                    s_acc_total++;
                    s_since_resync++;
                }
            }
            __syncthreads();
            if (s_accept) {
                for (int j = tid; j < n; j += BLOCK_THREADS) {
                    if (j == i) continue;
                    float xj = sx[j], yj = sy[j], cj = sc[j], sj = ss[j];
                    float ov_o = sat_ov_dev(ox, oy, oc, os, xj, yj, cj, sj, side);
                    float ov_n = sat_ov_dev(nx, ny, nc, ns, xj, yj, cj, sj, side);
                    if (ov_o > 0.0f || ov_n > 0.0f) {
                        sq_e[j] = fmaxf(0.0f, sq_e[j] + (ov_n * ov_n - ov_o * ov_o));
                    }
                }
                if (tid == 0) sq_e[i] = s_new_ei;
                chunk_acc++;
            }
            __syncthreads();
        } else if (kind == 3 && s_j >= 0) {
            int i = s_i, j = s_j;
            float ox = s_ox, oy = s_oy, oc = s_oc, os = s_os;
            float nx = s_nx, ny = s_ny, nc = s_nc, ns = s_ns;
            float ox2 = s_ox2, oy2 = s_oy2, oc2 = s_oc2, os2 = s_os2;
            float nx2 = s_nx2, ny2 = s_ny2, nc2 = s_nc2, ns2 = s_ns2;
            float ldE = 0.0f;
            float l_ei = 0.0f, l_ej = 0.0f;
            for (int k = tid; k < n; k += BLOCK_THREADS) {
                if (k == i || k == j) continue;
                float xk = sx[k], yk = sy[k], ck = sc[k], sk = ss[k];
                float o1 = sat_ov_dev(ox, oy, oc, os, xk, yk, ck, sk, side);
                float n1 = sat_ov_dev(nx, ny, nc, ns, xk, yk, ck, sk, side);
                float o2 = sat_ov_dev(ox2, oy2, oc2, os2, xk, yk, ck, sk, side);
                float n2 = sat_ov_dev(nx2, ny2, nc2, ns2, xk, yk, ck, sk, side);
                float n1s = n1 * n1, n2s = n2 * n2;
                l_ei += n1s;
                l_ej += n2s;
                ldE += (n1s - o1 * o1) + (n2s - o2 * o2);
            }
            float dE_other = block_reduce_sum(ldE, s_red);
            float ei_other = block_reduce_sum(l_ei, s_red);
            float ej_other = block_reduce_sum(l_ej, s_red);
            if (tid == 0) {
                float ov_ij_o = sat_ov_dev(ox, oy, oc, os, ox2, oy2, oc2, os2, side);
                float ov_ij_n = sat_ov_dev(nx, ny, nc, ns, nx2, ny2, nc2, ns2, side);
                float dE = dE_other + (ov_ij_n * ov_ij_n - ov_ij_o * ov_ij_o)
                    + (s_we_new - s_we_old) + (s_we_new2 - s_we_old2);
                bool acc = (dE <= 0.0f);
                if (!acc && !zero_t_mode) {
                    float arg = -dE * inv_T;
                    if (arg > -20.0f && rand_u01(s_rng) < __expf(arg)) acc = true;
                }
                if (acc) {
                    s_accept = 1;
                    s_E = fmaxf(0.0f, s_E + dE);
                    s_new_ei = ei_other + ov_ij_n * ov_ij_n + s_we_new;
                    s_new_ej = ej_other + ov_ij_n * ov_ij_n + s_we_new2;
                    sx[i] = nx; sy[i] = ny; sa[i] = s_na; sc[i] = nc; ss[i] = ns;
                    sx[j] = nx2; sy[j] = ny2; sa[j] = s_na2; sc[j] = nc2; ss[j] = ns2;
                    s_la[3]++;
                    s_acc_total++;
                    s_since_resync++;
                }
            }
            __syncthreads();
            if (s_accept) {
                for (int k = tid; k < n; k += BLOCK_THREADS) {
                    if (k == i || k == j) continue;
                    float xk = sx[k], yk = sy[k], ck = sc[k], sk = ss[k];
                    float o1 = sat_ov_dev(ox, oy, oc, os, xk, yk, ck, sk, side);
                    float n1 = sat_ov_dev(nx, ny, nc, ns, xk, yk, ck, sk, side);
                    float o2 = sat_ov_dev(ox2, oy2, oc2, os2, xk, yk, ck, sk, side);
                    float n2 = sat_ov_dev(nx2, ny2, nc2, ns2, xk, yk, ck, sk, side);
                    float d = (n1 * n1 - o1 * o1) + (n2 * n2 - o2 * o2);
                    if (d != 0.0f) sq_e[k] = fmaxf(0.0f, sq_e[k] + d);
                }
                if (tid == 0) { sq_e[i] = s_new_ei; sq_e[j] = s_new_ej; }
                chunk_acc++;
            }
            __syncthreads();
        } else if (kind == 4) {
            int cnt = s_cl_n;
            float ldE = 0.0f;
            for (int k = tid; k < n; k += BLOCK_THREADS) {
                bool in_cl = false;
                for (int m = 0; m < cnt; ++m) if (s_cl[m] == k) { in_cl = true; break; }
                if (in_cl) continue;
                float xk = sx[k], yk = sy[k], ck = sc[k], sk = ss[k];
                for (int m = 0; m < cnt; ++m) {
                    float ov_o = sat_ov_dev(s_cl_ox[m], s_cl_oy[m], s_cl_oc[m], s_cl_os[m], xk, yk, ck, sk, side);
                    float ov_n = sat_ov_dev(s_cl_nx[m], s_cl_ny[m], s_cl_nc[m], s_cl_ns[m], xk, yk, ck, sk, side);
                    ldE += (ov_n * ov_n - ov_o * ov_o);
                }
            }
            float dE_ext = block_reduce_sum(ldE, s_red);
            if (tid == 0) {
                float dE = dE_ext;
                for (int m = 0; m < cnt; ++m) {
                    dE += wall_e_dev(s_cl_nx[m], s_cl_ny[m], s_cl_nc[m], s_cl_ns[m], L, side)
                        - wall_e_dev(s_cl_ox[m], s_cl_oy[m], s_cl_oc[m], s_cl_os[m], L, side);
                }
                bool acc = (dE <= 0.0f);
                if (!acc && !zero_t_mode) {
                    float arg = -dE * inv_T;
                    if (arg > -20.0f && rand_u01(s_rng) < __expf(arg)) acc = true;
                }
                if (acc) {
                    s_accept = 1;
                    for (int m = 0; m < cnt; ++m) {
                        int idx = s_cl[m];
                        sx[idx] = s_cl_nx[m]; sy[idx] = s_cl_ny[m]; sa[idx] = s_cl_na[m];
                        sc[idx] = s_cl_nc[m]; ss[idx] = s_cl_ns[m];
                    }
                    s_la[4]++;
                    s_acc_total++;
                    s_since_resync = 9999; // force exact resync after cluster move
                }
            }
            __syncthreads();
            if (s_accept) chunk_acc++;
        }

        if (s_since_resync >= 500) {
            recompute_all_energy(n, L, side, sx, sy, sc, ss, sq_e, s_red, s_E, s_max_ov, s_max_wall);
            if (tid == 0) s_since_resync = 0;
            __syncthreads();
        }
    }

    recompute_all_energy(n, L, side, sx, sy, sc, ss, sq_e, s_red, s_E, s_max_ov, s_max_wall);

    for (int i = tid; i < n; i += BLOCK_THREADS) {
        d_x[base + i] = sx[i];
        d_y[base + i] = sy[i];
        d_a[base + i] = sa[i];
    }
    if (tid == 0) {
        d_rng[b] = s_rng;
        d_E[b] = s_E;
        d_max_ov[b] = s_max_ov;
        d_max_wall[b] = s_max_wall;
        if (!zero_t_mode) {
            float acc_r = (float)s_acc_total / (float)moves_per_block;
            float sp = d_step_p[b];
            float sa_s = d_step_a[b];
            if (acc_r < 0.20f) { sp *= 0.85f; sa_s *= 0.85f; }
            else if (acc_r > 0.48f) { sp *= 1.15f; sa_s *= 1.15f; }
            d_step_p[b] = fminf(fmaxf(sp, 0.002f), 0.35f);
            d_step_a[b] = fminf(fmaxf(sa_s, 0.001f), 0.30f);
        }
        for (int k = 0; k < 5; ++k) {
            atomicAdd(&d_stats_tried[k], s_lt[k]);
            atomicAdd(&d_stats_acc[k], s_la[k]);
        }
    }
}

static double sat_ov_f64(
    double x1, double y1, double a1,
    double x2, double y2, double a2,
    double side
) {
    double dx = x2 - x1, dy = y2 - y1;
    if (dx * dx + dy * dy >= 2.0 * side * side) return 0.0;
    double c1 = cos(a1), s1 = sin(a1);
    double c2 = cos(a2), s2 = sin(a2);
    double cc = fabs(c1 * c2 + s1 * s2);
    double cs = fabs(-c1 * s2 + s1 * c2);
    double ext = 0.5 * side * (1.0 + cc + cs);
    double d1 = fabs(dx * c1 + dy * s1);
    if (d1 >= ext) return 0.0;
    double d2 = fabs(-dx * s1 + dy * c1);
    if (d2 >= ext) return 0.0;
    double d3 = fabs(dx * c2 + dy * s2);
    if (d3 >= ext) return 0.0;
    double d4 = fabs(-dx * s2 + dy * c2);
    if (d4 >= ext) return 0.0;
    return std::min(std::min(ext - d1, ext - d2), std::min(ext - d3, ext - d4));
}

static void eval_host_f64(int n, const float *x, const float *y, const float *a, double &L_out, double &max_ov_out) {
    double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
    for (int i = 0; i < n; ++i) {
        double r = 0.5 * (fabs(cos((double)a[i])) + fabs(sin((double)a[i])));
        min_x = std::min(min_x, (double)x[i] - r);
        max_x = std::max(max_x, (double)x[i] + r);
        min_y = std::min(min_y, (double)y[i] - r);
        max_y = std::max(max_y, (double)y[i] + r);
    }
    L_out = std::max(max_x - min_x, max_y - min_y);
    double mov = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double ov = sat_ov_f64(x[i], y[i], a[i], x[j], y[j], a[j], 1.0);
            if (ov > mov) mov = ov;
        }
    }
    max_ov_out = mov;
}

static bool read_seeds_bin(
    const char *path,
    int &n, int &num_seeds, double &L_target,
    std::vector<SeedMetaHost> &meta,
    std::vector<float> &sx, std::vector<float> &sy, std::vector<float> &sa
) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open seeds bin: %s\n", path); return false; }
    int32_t magic = 0, ni = 0, ns = 0;
    double lt = 0.0;
    if (fread(&magic, 4, 1, f) != 1 || magic != SEED_MAGIC ||
        fread(&ni, 4, 1, f) != 1 ||
        fread(&ns, 4, 1, f) != 1 ||
        fread(&lt, 8, 1, f) != 1) {
        fprintf(stderr, "Bad seed header in %s\n", path);
        fclose(f);
        return false;
    }
    n = ni;
    num_seeds = ns;
    L_target = lt;
    if (n <= 0 || n > MAX_N || num_seeds <= 0) {
        fprintf(stderr, "Invalid seed dims n=%d num_seeds=%d\n", n, num_seeds);
        fclose(f);
        return false;
    }
    meta.resize(num_seeds);
    sx.resize((size_t)num_seeds * n);
    sy.resize((size_t)num_seeds * n);
    sa.resize((size_t)num_seeds * n);
    for (int s = 0; s < num_seeds; ++s) {
        if (fread(&meta[s].theta1, 4, 1, f) != 1 ||
            fread(&meta[s].theta2, 4, 1, f) != 1 ||
            fread(meta[s].tag, 1, 32, f) != 32) {
            fprintf(stderr, "Truncated seed meta at %d\n", s);
            fclose(f);
            return false;
        }
        meta[s].tag[31] = '\0';
        size_t off = (size_t)s * n;
        for (int i = 0; i < n; ++i) {
            float xyz[3];
            if (fread(xyz, 4, 3, f) != 3) {
                fprintf(stderr, "Truncated seed data at s=%d i=%d\n", s, i);
                fclose(f);
                return false;
            }
            sx[off + i] = xyz[0];
            sy[off + i] = xyz[1];
            sa[off + i] = xyz[2];
        }
    }
    fclose(f);
    return true;
}

static uint64_t splitmix64(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

int main(int argc, char **argv) {
    // MANDATORY GPU 0 GUARD (NEVER TOUCH GPU 1 RTX 3060)
    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) {
        fprintf(stderr, "ABORT: cudaSetDevice(0) failed: %s\n", cudaGetErrorString(ce));
        return 1;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if (!strstr(prop.name, "5060")) {
        fprintf(stderr, "ABORT: GPU 0 is %s (expected RTX 5060 Ti)\n", prop.name);
        return 1;
    }

    const char *seeds_path = nullptr;
    const char *out_jsonl = nullptr;
    double seconds = 15.0;
    int num_temps = 16;
    float side_clr = 1e-6f;
    int top_k = 24;
    uint64_t seed = 42;
    float l_ratchet = 0.002f;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seeds" && i + 1 < argc) seeds_path = argv[++i];
        else if (arg == "--out-jsonl" && i + 1 < argc) out_jsonl = argv[++i];
        else if (arg == "--seconds" && i + 1 < argc) seconds = atof(argv[++i]);
        else if (arg == "--temps" && i + 1 < argc) num_temps = atoi(argv[++i]);
        else if (arg == "--side-clr" && i + 1 < argc) side_clr = (float)atof(argv[++i]);
        else if (arg == "--top-k" && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (arg == "--l-ratchet" && i + 1 < argc) l_ratchet = (float)atof(argv[++i]);
        else {
            fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
            return 1;
        }
    }
    if (!seeds_path || !out_jsonl) {
        fprintf(stderr, "Usage: gpu_band_ptsa --seeds <bin> --out-jsonl <path> [--seconds 15] [--temps 16] [--side-clr 1e-6] [--top-k 24] [--seed 42] [--l-ratchet 0.002]\n");
        return 1;
    }

    int n = 0, num_seeds = 0;
    double L_target = 0.0;
    std::vector<SeedMetaHost> meta;
    std::vector<float> seed_x, seed_y, seed_a;
    if (!read_seeds_bin(seeds_path, n, num_seeds, L_target, meta, seed_x, seed_y, seed_a)) {
        return 1;
    }

    int num_blocks = num_seeds * num_temps;
    float side = 1.0f + side_clr;

    // Temperature ladder (log-spaced from 1.5e-6 to 8e-3 for ov^2 energy)
    float T_min = 1.5e-6f;
    float T_max = 8.0e-3f;
    std::vector<float> ladder(num_temps);
    for (int r = 0; r < num_temps; ++r) {
        float frac = (num_temps > 1) ? (float)r / (float)(num_temps - 1) : 0.0f;
        ladder[r] = T_min * powf(T_max / T_min, frac);
    }

    std::vector<float> h_x((size_t)num_blocks * n), h_y((size_t)num_blocks * n), h_a((size_t)num_blocks * n);
    std::vector<float> h_th1(num_blocks), h_th2(num_blocks), h_L(num_blocks);
    std::vector<float> h_temp(num_blocks), h_step_p(num_blocks), h_step_a(num_blocks);
    std::vector<uint64_t> h_rng(num_blocks);
    std::vector<int> h_rung(num_blocks);

    uint64_t sm = seed ^ ((uint64_t)n * 0x517cc1b727220a95ULL);
    for (int s = 0; s < num_seeds; ++s) {
        for (int r = 0; r < num_temps; ++r) {
            int b = s * num_temps + r;
            memcpy(&h_x[(size_t)b * n], &seed_x[(size_t)s * n], n * sizeof(float));
            memcpy(&h_y[(size_t)b * n], &seed_y[(size_t)s * n], n * sizeof(float));
            memcpy(&h_a[(size_t)b * n], &seed_a[(size_t)s * n], n * sizeof(float));
            h_th1[b] = meta[s].theta1;
            h_th2[b] = meta[s].theta2;
            h_L[b] = (float)L_target;
            h_temp[b] = ladder[r];
            float frac = (num_temps > 1) ? (float)r / (float)(num_temps - 1) : 0.0f;
            h_step_p[b] = 0.015f + 0.14f * frac;
            h_step_a[b] = 0.010f + 0.09f * frac;
            h_rng[b] = splitmix64(sm) | 1ULL;
            h_rung[b] = r;
        }
    }

    float *d_x, *d_y, *d_a, *d_th1, *d_th2, *d_L, *d_temp, *d_step_p, *d_step_a;
    float *d_E, *d_max_ov, *d_max_wall;
    uint64_t *d_rng;
    unsigned long long *d_stats_tried, *d_stats_acc;

    size_t sz_sq = (size_t)num_blocks * n * sizeof(float);
    size_t sz_b = (size_t)num_blocks * sizeof(float);
    cudaMalloc(&d_x, sz_sq); cudaMalloc(&d_y, sz_sq); cudaMalloc(&d_a, sz_sq);
    cudaMalloc(&d_th1, sz_b); cudaMalloc(&d_th2, sz_b); cudaMalloc(&d_L, sz_b);
    cudaMalloc(&d_temp, sz_b); cudaMalloc(&d_step_p, sz_b); cudaMalloc(&d_step_a, sz_b);
    cudaMalloc(&d_E, sz_b); cudaMalloc(&d_max_ov, sz_b); cudaMalloc(&d_max_wall, sz_b);
    cudaMalloc(&d_rng, (size_t)num_blocks * sizeof(uint64_t));
    cudaMalloc(&d_stats_tried, 5 * sizeof(unsigned long long));
    cudaMalloc(&d_stats_acc, 5 * sizeof(unsigned long long));

    cudaMemcpy(d_x, h_x.data(), sz_sq, cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h_y.data(), sz_sq, cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), sz_sq, cudaMemcpyHostToDevice);
    cudaMemcpy(d_th1, h_th1.data(), sz_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_th2, h_th2.data(), sz_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_L, h_L.data(), sz_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_temp, h_temp.data(), sz_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_step_p, h_step_p.data(), sz_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_step_a, h_step_a.data(), sz_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rng, h_rng.data(), (size_t)num_blocks * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemset(d_stats_tried, 0, 5 * sizeof(unsigned long long));
    cudaMemset(d_stats_acc, 0, 5 * sizeof(unsigned long long));

    std::vector<float> h_E(num_blocks), h_max_ov(num_blocks), h_max_wall(num_blocks);
    std::vector<float> group_L(num_seeds, (float)L_target);
    std::vector<ExportCand> saved_snaps;

    const int moves_per_chunk = 2500;
    uint64_t total_moves = 0;
    uint64_t pt_tried = 0, pt_acc = 0;
    int ratchet_cnt = 0;
    int chunks = 0;

    auto t0 = std::chrono::steady_clock::now();
    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (chunks > 0 && elapsed >= seconds) break;

        ptsa_chunk_kernel<<<num_blocks, BLOCK_THREADS>>>(
            n, moves_per_chunk, side,
            d_x, d_y, d_a, d_th1, d_th2, d_L, d_temp, d_step_p, d_step_a,
            d_rng, d_E, d_max_ov, d_max_wall, d_stats_tried, d_stats_acc, 0
        );
        cudaError_t kerr = cudaGetLastError();
        if (kerr != cudaSuccess) {
            fprintf(stderr, "CUDA kernel error: %s\n", cudaGetErrorString(kerr));
            return 1;
        }
        cudaMemcpy(h_E.data(), d_E, sz_b, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_max_ov.data(), d_max_ov, sz_b, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_max_wall.data(), d_max_wall, sz_b, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_step_p.data(), d_step_p, sz_b, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_step_a.data(), d_step_a, sz_b, cudaMemcpyDeviceToHost);
        total_moves += (uint64_t)num_blocks * moves_per_chunk;
        chunks++;

        // Parallel tempering swaps (swap temp/steps between blocks mapped to adjacent rungs)
        bool temp_changed = false;
        bool l_changed = false;
        for (int s = 0; s < num_seeds; ++s) {
            std::vector<int> rung_to_blk(num_temps, -1);
            for (int r = 0; r < num_temps; ++r) {
                int b = s * num_temps + r;
                rung_to_blk[h_rung[b]] = b;
            }
            int start_r = (chunks & 1);
            for (int r = start_r; r + 1 < num_temps; r += 2) {
                int b1 = rung_to_blk[r];
                int b2 = rung_to_blk[r + 1];
                if (b1 < 0 || b2 < 0) continue;
                float beta1 = 1.0f / ladder[r];
                float beta2 = 1.0f / ladder[r + 1];
                float arg = (beta1 - beta2) * (h_E[b1] - h_E[b2]);
                pt_tried++;
                double u = (double)(splitmix64(sm) >> 11) * (1.0 / (double)(1ULL << 53));
                if (arg >= 0.0f || (arg > -25.0f && u < exp((double)arg))) {
                    std::swap(h_rung[b1], h_rung[b2]);
                    std::swap(h_temp[b1], h_temp[b2]);
                    std::swap(h_step_p[b1], h_step_p[b2]);
                    std::swap(h_step_a[b1], h_step_a[b2]);
                    temp_changed = true;
                    pt_acc++;
                }
            }

            // Adaptive L_box ratchet when any replica in group achieves max_ov < 0.0015 & wall < 1e-4
            int best_b = -1;
            float best_ov = 1e30f;
            for (int r = 0; r < num_temps; ++r) {
                int b = s * num_temps + r;
                if (h_max_ov[b] < 0.0015f && h_max_wall[b] < 1e-4f && h_max_ov[b] < best_ov) {
                    best_ov = h_max_ov[b];
                    best_b = b;
                }
            }
            if (best_b >= 0) {
                ExportCand snap;
                snap.n = n;
                snap.x.resize(n); snap.y.resize(n); snap.a.resize(n);
                cudaMemcpy(snap.x.data(), d_x + (size_t)best_b * n, n * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(snap.y.data(), d_y + (size_t)best_b * n, n * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(snap.a.data(), d_a + (size_t)best_b * n, n * sizeof(float), cudaMemcpyDeviceToHost);
                eval_host_f64(n, snap.x.data(), snap.y.data(), snap.a.data(), snap.L_est, snap.max_ov);
                snap.energy = h_E[best_b];
                snap.source = std::string("rt_") + meta[s].tag;
                saved_snaps.push_back(std::move(snap));

                // Shrink group L_box and homothetically scale all replicas in group
                float old_L = group_L[s];
                float new_L = old_L - l_ratchet;
                if (new_L > 1.5f) {
                    float scale = new_L / old_L;
                    group_L[s] = new_L;
                    for (int r = 0; r < num_temps; ++r) {
                        int b = s * num_temps + r;
                        std::vector<float> tx(n), ty(n);
                        cudaMemcpy(tx.data(), d_x + (size_t)b * n, n * sizeof(float), cudaMemcpyDeviceToHost);
                        cudaMemcpy(ty.data(), d_y + (size_t)b * n, n * sizeof(float), cudaMemcpyDeviceToHost);
                        for (int i = 0; i < n; ++i) {
                            tx[i] *= scale;
                            ty[i] *= scale;
                        }
                        cudaMemcpy(d_x + (size_t)b * n, tx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_y + (size_t)b * n, ty.data(), n * sizeof(float), cudaMemcpyHostToDevice);
                        h_L[b] = new_L;
                    }
                    l_changed = true;
                    ratchet_cnt++;
                }
            }
        }
        if (temp_changed) {
            cudaMemcpy(d_temp, h_temp.data(), sz_b, cudaMemcpyHostToDevice);
            cudaMemcpy(d_step_p, h_step_p.data(), sz_b, cudaMemcpyHostToDevice);
            cudaMemcpy(d_step_a, h_step_a.data(), sz_b, cudaMemcpyHostToDevice);
        }
        if (l_changed) {
            cudaMemcpy(d_L, h_L.data(), sz_b, cudaMemcpyHostToDevice);
        }
    }

    // Final Zero-T Quench (20,000 stress-biased moves on every block)
    ptsa_chunk_kernel<<<num_blocks, BLOCK_THREADS>>>(
        n, 20000, side,
        d_x, d_y, d_a, d_th1, d_th2, d_L, d_temp, d_step_p, d_step_a,
        d_rng, d_E, d_max_ov, d_max_wall, d_stats_tried, d_stats_acc, 1
    );
    cudaDeviceSynchronize();
    total_moves += (uint64_t)num_blocks * 20000ULL;

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    cudaMemcpy(h_x.data(), d_x, sz_sq, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y.data(), d_y, sz_sq, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_a.data(), d_a, sz_sq, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_E.data(), d_E, sz_b, cudaMemcpyDeviceToHost);
    unsigned long long h_st[5], h_sa[5];
    cudaMemcpy(h_st, d_stats_tried, 5 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sa, d_stats_acc, 5 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    // Build candidate pool: best replica per seed + saved ratchet snapshots
    std::vector<ExportCand> pool = std::move(saved_snaps);
    double global_min_ov = 1e30;
    double global_best_E = 1e30;
    std::string best_tag;
    for (int s = 0; s < num_seeds; ++s) {
        int best_b = s * num_temps;
        for (int r = 1; r < num_temps; ++r) {
            int b = s * num_temps + r;
            if (h_E[b] < h_E[best_b]) best_b = b;
        }
        ExportCand c;
        c.n = n;
        c.x.assign(h_x.begin() + (size_t)best_b * n, h_x.begin() + (size_t)(best_b + 1) * n);
        c.y.assign(h_y.begin() + (size_t)best_b * n, h_y.begin() + (size_t)(best_b + 1) * n);
        c.a.assign(h_a.begin() + (size_t)best_b * n, h_a.begin() + (size_t)(best_b + 1) * n);
        eval_host_f64(n, c.x.data(), c.y.data(), c.a.data(), c.L_est, c.max_ov);
        c.energy = h_E[best_b];
        c.source = meta[s].tag;
        if (c.max_ov < global_min_ov) {
            global_min_ov = c.max_ov;
            best_tag = c.source;
        }
        if (c.energy < global_best_E) global_best_E = c.energy;
        pool.push_back(std::move(c));
    }
    for (const auto &c : pool) {
        if (c.max_ov < global_min_ov) {
            global_min_ov = c.max_ov;
            best_tag = c.source;
        }
    }

    // Sort by (max_ov < 0.025, L_est, max_ov)
    std::sort(pool.begin(), pool.end(), [](const ExportCand &a, const ExportCand &b) {
        bool fa = (a.max_ov < 0.025);
        bool fb = (b.max_ov < 0.025);
        if (fa != fb) return fa > fb;
        if (fa && fabs(a.L_est - b.L_est) > 1e-6) return a.L_est < b.L_est;
        return a.max_ov < b.max_ov;
    });

    int emit = std::min(top_k, (int)pool.size());
    FILE *out = fopen(out_jsonl, "w");
    if (!out) {
        fprintf(stderr, "Cannot write %s\n", out_jsonl);
        return 1;
    }
    for (int k = 0; k < emit; ++k) {
        const auto &c = pool[k];
        fprintf(out, "{\"n\":%d,\"L_est\":%.12f,\"max_ov\":%.8f,\"source\":\"%s\",\"squares\":[",
                c.n, c.L_est, c.max_ov, c.source.c_str());
        for (int i = 0; i < c.n; ++i) {
            if (i > 0) fputc(',', out);
            fprintf(out, "{\"square_id\":%d,\"x\":\"%.12f\",\"y\":\"%.12f\",\"angle\":\"%.12f\"}",
                    i, (double)c.x[i], (double)c.y[i], (double)c.a[i]);
        }
        fprintf(out, "]}\n");
    }
    fclose(out);

    double mmvs = (double)total_moves / (dt * 1e6);
    double pt_rate = pt_tried > 0 ? 100.0 * (double)pt_acc / (double)pt_tried : 0.0;
    printf("gpu_band_ptsa GPU=%s n=%d seeds=%d temps=%d blocks=%d chunks=%d dt=%.2fs rate=%.2fMmv/s pt_acc=%.1f%% ratchets=%d min_ov=%.6f best_E=%.6f best_tag=%s emit=%d\n",
           prop.name, n, num_seeds, num_temps, num_blocks, chunks, dt, mmvs, pt_rate, ratchet_cnt,
           global_min_ov, global_best_E, best_tag.c_str(), emit);
    const char *mnames[5] = {"stress", "unif", "flip", "pair", "cluster"};
    printf("  move_acc:");
    for (int k = 0; k < 5; ++k) {
        double r = h_st[k] > 0 ? 100.0 * (double)h_sa[k] / (double)h_st[k] : 0.0;
        printf(" %s=%.1f%%", mnames[k], r);
    }
    printf("\n");

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_a);
    cudaFree(d_th1); cudaFree(d_th2); cudaFree(d_L);
    cudaFree(d_temp); cudaFree(d_step_p); cudaFree(d_step_a);
    cudaFree(d_E); cudaFree(d_max_ov); cudaFree(d_max_wall);
    cudaFree(d_rng); cudaFree(d_stats_tried); cudaFree(d_stats_acc);
    return 0;
}
