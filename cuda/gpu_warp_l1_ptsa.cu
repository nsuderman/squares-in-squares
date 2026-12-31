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
static constexpr int WARP_THREADS = 32;
static constexpr int GRID_MAX = 24;
static constexpr int GRID_CELLS = GRID_MAX * GRID_MAX; // 576
static constexpr int SEED_MAGIC = 0x53454544;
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
    bool is_cur;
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
    return fminf(fminf(ext - d1, ext - d2), fminf(ext - d3, ext - d4));
}

__device__ __forceinline__ float wall_e_l1(float x, float y, float c, float s, float L, float side) {
    float r = 0.5f * side * (fabsf(c) + fabsf(s));
    float vl = fmaxf(0.0f, r - x);
    float vr = fmaxf(0.0f, x + r - L);
    float vb = fmaxf(0.0f, r - y);
    float vt = fmaxf(0.0f, y + r - L);
    return 4.0f * (vl + vr + vb + vt);
}

__device__ __forceinline__ float wall_max_dev(float x, float y, float c, float s, float L, float side) {
    float r = 0.5f * side * (fabsf(c) + fabsf(s));
    float vl = fmaxf(0.0f, r - x);
    float vr = fmaxf(0.0f, x + r - L);
    float vb = fmaxf(0.0f, r - y);
    float vt = fmaxf(0.0f, y + r - L);
    return fmaxf(fmaxf(vl, vr), fmaxf(vb, vt));
}

__device__ __forceinline__ float warp_sum(float val) {
    for (int off = 16; off > 0; off >>= 1) val += __shfl_down_sync(0xffffffff, val, off);
    return __shfl_sync(0xffffffff, val, 0);
}

__device__ __forceinline__ float warp_max(float val) {
    for (int off = 16; off > 0; off >>= 1) val = fmaxf(val, __shfl_down_sync(0xffffffff, val, off));
    return __shfl_sync(0xffffffff, val, 0);
}

__device__ __forceinline__ int cell_xy(float x, float y, float inv_cell, int gdim, int &gx, int &gy) {
    gx = min(gdim - 1, max(0, (int)floorf(x * inv_cell)));
    gy = min(gdim - 1, max(0, (int)floorf(y * inv_cell)));
    return gy * gdim + gx;
}

__device__ __forceinline__ void grid_remove(int i, int16_t *g_head, int16_t *g_next, int16_t *g_prev, int16_t *g_cell) {
    int c = (int)g_cell[i];
    int p = (int)g_prev[i];
    int nx = (int)g_next[i];
    if (p >= 0) g_next[p] = (int16_t)nx;
    else g_head[c] = (int16_t)nx;
    if (nx >= 0) g_prev[nx] = (int16_t)p;
}

__device__ __forceinline__ void grid_insert(int i, int c, int16_t *g_head, int16_t *g_next, int16_t *g_prev, int16_t *g_cell) {
    int h = (int)g_head[c];
    g_next[i] = (int16_t)h;
    g_prev[i] = -1;
    if (h >= 0) g_prev[h] = (int16_t)i;
    g_head[c] = (int16_t)i;
    g_cell[i] = (int16_t)c;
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

__device__ void recompute_all_grid(
    int n, float L, float side, float inv_cell, int gdim,
    const float *sx, const float *sy, const float *sc, const float *ss,
    const int16_t *g_head, const int16_t *g_next,
    float *sq_e, float &s_E, float &s_max_ov, float &s_max_wall
) {
    int tid = threadIdx.x;
    float local_sum = 0.0f;
    float local_mov = 0.0f;
    float local_mwall = 0.0f;
    for (int i = tid; i < n; i += WARP_THREADS) {
        float xi = sx[i], yi = sy[i], ci = sc[i], si = ss[i];
        int gx, gy;
        cell_xy(xi, yi, inv_cell, gdim, gx, gy);
        float we = wall_e_l1(xi, yi, ci, si, L, side);
        float wm = wall_max_dev(xi, yi, ci, si, L, side);
        if (wm > local_mwall) local_mwall = wm;
        float ei = we;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = gy + dy;
            if (cy < 0 || cy >= gdim) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = gx + dx;
                if (cx < 0 || cx >= gdim) continue;
                int j = (int)g_head[cy * gdim + cx];
                while (j >= 0) {
                    if (j != i) {
                        float ov = sat_ov_dev(xi, yi, ci, si, sx[j], sy[j], sc[j], ss[j], side);
                        if (ov > 0.0f) {
                            ei += ov;
                            if (ov > local_mov) local_mov = ov;
                        }
                    }
                    j = (int)g_next[j];
                }
            }
        }
        sq_e[i] = ei;
        local_sum += 0.5f * (ei + we);
    }
    float total_e = warp_sum(local_sum);
    float max_ov = warp_max(local_mov);
    float max_w = warp_max(local_mwall);
    if (tid == 0) {
        s_E = total_e;
        s_max_ov = max_ov;
        s_max_wall = max_w;
    }
    __syncwarp();
}

// Compute pair delta energy & new_ei contribution of single square `i` (skipping `skip1` and `skip2`)
// using 9-cell (same cell) or 18-cell (different cell) parallel warp evaluation!
__device__ __forceinline__ void eval_single_warp(
    int tid, int gdim,
    int ogx, int ogy, int ngx, int ngy,
    int skip1, int skip2,
    float ox, float oy, float oc, float os,
    float nx, float ny, float nc, float ns,
    float side,
    const float *sx, const float *sy, const float *sc, const float *ss,
    const int16_t *g_head, const int16_t *g_next,
    float &dE_out, float &new_ei_out
) {
    bool same_cell = (ogx == ngx && ogy == ngy);
    float ldE = 0.0f;
    float l_nei = 0.0f;
    if (same_cell) {
        if (tid < 9) {
            int dx = (tid % 3) - 1;
            int dy = (tid / 3) - 1;
            int cx = ogx + dx;
            int cy = ogy + dy;
            if (cx >= 0 && cx < gdim && cy >= 0 && cy < gdim) {
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float xk = sx[k], yk = sy[k], ck = sc[k], sk = ss[k];
                        float oo = sat_ov_dev(ox, oy, oc, os, xk, yk, ck, sk, side);
                        float on = sat_ov_dev(nx, ny, nc, ns, xk, yk, ck, sk, side);
                        ldE += (on - oo);
                        l_nei += on;
                    }
                    k = (int)g_next[k];
                }
            }
        }
    } else {
        if (tid < 9) {
            int dx = (tid % 3) - 1;
            int dy = (tid / 3) - 1;
            int cx = ogx + dx;
            int cy = ogy + dy;
            if (cx >= 0 && cx < gdim && cy >= 0 && cy < gdim) {
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float oo = sat_ov_dev(ox, oy, oc, os, sx[k], sy[k], sc[k], ss[k], side);
                        ldE -= oo;
                    }
                    k = (int)g_next[k];
                }
            }
        } else if (tid < 18) {
            int t = tid - 9;
            int dx = (t % 3) - 1;
            int dy = (t / 3) - 1;
            int cx = ngx + dx;
            int cy = ngy + dy;
            if (cx >= 0 && cx < gdim && cy >= 0 && cy < gdim) {
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float on = sat_ov_dev(nx, ny, nc, ns, sx[k], sy[k], sc[k], ss[k], side);
                        ldE += on;
                        l_nei += on;
                    }
                    k = (int)g_next[k];
                }
            }
        }
    }
    dE_out = warp_sum(ldE);
    new_ei_out = warp_sum(l_nei);
}

// Race-free 2-phase sq_e[k] update for square `i` moving from (ogx, ogy) -> (ngx, ngy).
__device__ __forceinline__ void update_sq_e_warp(
    int tid, int gdim,
    int ogx, int ogy, int ngx, int ngy,
    int skip1, int skip2,
    float ox, float oy, float oc, float os,
    float nx, float ny, float nc, float ns,
    float side,
    const float *sx, const float *sy, const float *sc, const float *ss,
    const int16_t *g_head, const int16_t *g_next,
    float *sq_e
) {
    if (ogx == ngx && ogy == ngy) {
        if (tid < 9) {
            int dx = (tid % 3) - 1;
            int dy = (tid / 3) - 1;
            int cx = ogx + dx;
            int cy = ogy + dy;
            if (cx >= 0 && cx < gdim && cy >= 0 && cy < gdim) {
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float xk = sx[k], yk = sy[k], ck = sc[k], sk = ss[k];
                        float oo = sat_ov_dev(ox, oy, oc, os, xk, yk, ck, sk, side);
                        float on = sat_ov_dev(nx, ny, nc, ns, xk, yk, ck, sk, side);
                        if (oo > 0.0f || on > 0.0f) {
                            sq_e[k] = fmaxf(0.0f, sq_e[k] + (on - oo));
                        }
                    }
                    k = (int)g_next[k];
                }
            }
        }
        __syncwarp();
    } else {
        // Pass 1: subtract old overlap (distinct 9 cells -> zero races)
        if (tid < 9) {
            int dx = (tid % 3) - 1;
            int dy = (tid / 3) - 1;
            int cx = ogx + dx;
            int cy = ogy + dy;
            if (cx >= 0 && cx < gdim && cy >= 0 && cy < gdim) {
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float oo = sat_ov_dev(ox, oy, oc, os, sx[k], sy[k], sc[k], ss[k], side);
                        if (oo > 0.0f) sq_e[k] = fmaxf(0.0f, sq_e[k] - oo);
                    }
                    k = (int)g_next[k];
                }
            }
        }
        __syncwarp();
        // Pass 2: add new overlap (distinct 9 cells -> zero races)
        if (tid < 9) {
            int dx = (tid % 3) - 1;
            int dy = (tid / 3) - 1;
            int cx = ngx + dx;
            int cy = ngy + dy;
            if (cx >= 0 && cx < gdim && cy >= 0 && cy < gdim) {
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float on = sat_ov_dev(nx, ny, nc, ns, sx[k], sy[k], sc[k], ss[k], side);
                        if (on > 0.0f) sq_e[k] += on;
                    }
                    k = (int)g_next[k];
                }
            }
        }
        __syncwarp();
    }
}

__global__ void warp_l1_ptsa_kernel(
    int n,
    int moves_per_block,
    float side,
    float *d_x, float *d_y, float *d_a,
    const float *d_th1, const float *d_th2,
    const float *d_L,
    const float *d_temp,
    float *d_step_p, float *d_step_a,
    uint64_t *d_rng,
    float *d_E, float *d_max_ov, float *d_max_wall, float *d_max_drift,
    unsigned long long *d_stats_tried,   // [5]
    unsigned long long *d_stats_acc,     // [5]
    int zero_t_mode
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 0..31
    int base = b * n;

    __shared__ float sx[MAX_N], sy[MAX_N], sa[MAX_N], sc[MAX_N], ss[MAX_N], sq_e[MAX_N];
    __shared__ int16_t g_head[GRID_CELLS];
    __shared__ int16_t g_next[MAX_N], g_prev[MAX_N], g_cell[MAX_N];
    __shared__ uint64_t s_rng;
    __shared__ float s_E, s_max_ov, s_max_wall, s_max_drift;
    __shared__ int s_kind, s_i, s_j, s_ogx, s_ogy, s_ngx, s_ngy, s_ogx2, s_ogy2, s_ngx2, s_ngy2, s_oc, s_nc, s_oc2, s_nc2;
    __shared__ float s_ox, s_oy, s_ocos, s_osin, s_nx, s_ny, s_na, s_ncos, s_nsin;
    __shared__ float s_ox2, s_oy2, s_ocos2, s_osin2, s_nx2, s_ny2, s_na2, s_ncos2, s_nsin2;
    __shared__ float s_we_o, s_we_n, s_we_o2, s_we_n2;
    __shared__ unsigned long long s_lt[5], s_la[5];

    float L = d_L[b];
    float cell_size = fmaxf(1.50f, L / (float)(GRID_MAX - 1));
    float inv_cell = 1.0f / cell_size;
    int gdim = min(GRID_MAX, (int)ceilf(L * inv_cell) + 1);
    if (gdim < 1) gdim = 1;

    float T = zero_t_mode ? 1e-10f : d_temp[b];
    float inv_T = 1.0f / fmaxf(T, 1e-12f);
    float step_p = zero_t_mode ? 0.004f : d_step_p[b];
    float step_a = zero_t_mode ? 0.003f : d_step_a[b];
    float th1 = d_th1[b];
    float th2 = d_th2[b];

    for (int i = tid; i < n; i += WARP_THREADS) {
        float x = d_x[base + i];
        float y = d_y[base + i];
        float a = wrap_pi4(d_a[base + i]);
        sx[i] = x; sy[i] = y; sa[i] = a;
        __sincosf(a, &ss[i], &sc[i]);
    }
    for (int c = tid; c < GRID_CELLS; c += WARP_THREADS) {
        g_head[c] = -1;
    }
    __syncwarp();

    if (tid == 0) {
        for (int i = 0; i < n; ++i) {
            int gx, gy;
            int c = cell_xy(sx[i], sy[i], inv_cell, gdim, gx, gy);
            grid_insert(i, c, g_head, g_next, g_prev, g_cell);
        }
        s_rng = d_rng[b];
        s_max_drift = 0.0f;
        for (int k = 0; k < 5; ++k) { s_lt[k] = 0; s_la[k] = 0; }
    }
    __syncwarp();

    recompute_all_grid(n, L, side, inv_cell, gdim, sx, sy, sc, ss, g_head, g_next, sq_e, s_E, s_max_ov, s_max_wall);

    int acc_total = 0;
    int since_resync = 0;

    for (int mv = 0; mv < moves_per_block; ++mv) {
        if (tid == 0) {
            int pk = (int)(xorshift64(s_rng) % 100ULL);
            int kind;
            if (zero_t_mode) {
                kind = (pk < 68) ? 0 : (pk < 88 ? 1 : 3);
            } else {
                if (pk < 42) kind = 0;
                else if (pk < 64) kind = 1;
                else if (pk < 78) kind = 2;
                else if (pk < 92) kind = 3;
                else kind = 4;
            }
            s_kind = kind;
            s_lt[kind]++;
            s_j = -1;

            if (kind <= 2 || kind == 4) {
                int i = (kind == 1)
                    ? (int)(xorshift64(s_rng) % (uint64_t)n)
                    : pick_stressed(n, sq_e, s_rng);
                s_i = i;
                s_ox = sx[i]; s_oy = sy[i]; s_ocos = sc[i]; s_osin = ss[i];
                s_oc = cell_xy(s_ox, s_oy, inv_cell, gdim, s_ogx, s_ogy);
                if (kind == 2) {
                    int ch = (int)(xorshift64(s_rng) % 7ULL);
                    float na = 0.0f;
                    if (ch == 1) na = th1;
                    else if (ch == 2) na = -th1;
                    else if (ch == 3) na = th2;
                    else if (ch == 4) na = -th2;
                    else if (ch == 5) na = QRTR_PI_F;
                    else if (ch == 6) na = -QRTR_PI_F;
                    s_na = wrap_pi4(na);
                    s_nx = s_ox + rand_sym(s_rng) * 0.22f;
                    s_ny = s_oy + rand_sym(s_rng) * 0.22f;
                } else if (kind == 4) {
                    // Non-local void teleport: sample 4 random points, pick lowest-occupancy cell
                    int best_cnt = 100000;
                    float bx = 0.5f * L, by = 0.5f * L;
                    for (int tr = 0; tr < 4; ++tr) {
                        float tx = 0.5f + rand_u01(s_rng) * fmaxf(0.1f, L - 1.0f);
                        float ty = 0.5f + rand_u01(s_rng) * fmaxf(0.1f, L - 1.0f);
                        int cgx, cgy;
                        int cc = cell_xy(tx, ty, inv_cell, gdim, cgx, cgy);
                        int cnt = 0;
                        for (int q = (int)g_head[cc]; q >= 0 && cnt < 12; q = (int)g_next[q]) cnt++;
                        if (cnt < best_cnt) { best_cnt = cnt; bx = tx; by = ty; }
                    }
                    s_nx = bx; s_ny = by;
                    int ch = (int)(xorshift64(s_rng) % 7ULL);
                    float na = 0.0f;
                    if (ch == 1) na = th1;
                    else if (ch == 2) na = -th1;
                    else if (ch == 3) na = th2;
                    else if (ch == 4) na = -th2;
                    else if (ch == 5) na = QRTR_PI_F;
                    else if (ch == 6) na = -QRTR_PI_F;
                    s_na = wrap_pi4(na);
                } else {
                    float sp = step_p;
                    float sa_s = step_a;
                    if (zero_t_mode) {
                        float frac = (float)mv / (float)moves_per_block;
                        float decay = 1.0f - 0.875f * frac; // 0.004 -> 0.0005
                        sp *= decay;
                        sa_s *= decay;
                    }
                    s_nx = s_ox + rand_sym(s_rng) * sp;
                    s_ny = s_oy + rand_sym(s_rng) * sp;
                    s_na = wrap_pi4(sa[i] + rand_sym(s_rng) * sa_s);
                }
                __sincosf(s_na, &s_nsin, &s_ncos);
                float r_n = 0.5f * side * (fabsf(s_ncos) + fabsf(s_nsin));
                s_nx = fminf(fmaxf(s_nx, r_n - 0.04f), L - r_n + 0.04f);
                s_ny = fminf(fmaxf(s_ny, r_n - 0.04f), L - r_n + 0.04f);
                s_nc = cell_xy(s_nx, s_ny, inv_cell, gdim, s_ngx, s_ngy);
                s_we_o = wall_e_l1(s_ox, s_oy, s_ocos, s_osin, L, side);
                s_we_n = wall_e_l1(s_nx, s_ny, s_ncos, s_nsin, L, side);
            } else {
                // Kind 3: Nearby 2-square push / angle-swap / center-swap from 3x3 grid!
                int i = pick_stressed(n, sq_e, s_rng);
                s_i = i;
                s_ox = sx[i]; s_oy = sy[i]; s_ocos = sc[i]; s_osin = ss[i];
                s_oc = cell_xy(s_ox, s_oy, inv_cell, gdim, s_ogx, s_ogy);
                int j = -1;
                int seen = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    int cy = s_ogy + dy;
                    if (cy < 0 || cy >= gdim) continue;
                    for (int dx = -1; dx <= 1; ++dx) {
                        int cx = s_ogx + dx;
                        if (cx < 0 || cx >= gdim) continue;
                        int cand = (int)g_head[cy * gdim + cx];
                        while (cand >= 0) {
                            if (cand != i) {
                                float ddx = sx[cand] - s_ox, ddy = sy[cand] - s_oy;
                                if (ddx * ddx + ddy * ddy < 2.6f) {
                                    seen++;
                                    if ((int)(xorshift64(s_rng) % (uint64_t)seen) == 0) j = cand;
                                }
                            }
                            cand = (int)g_next[cand];
                        }
                    }
                }
                s_j = j;
                if (j >= 0) {
                    s_ox2 = sx[j]; s_oy2 = sy[j]; s_ocos2 = sc[j]; s_osin2 = ss[j];
                    s_oc2 = cell_xy(s_ox2, s_oy2, inv_cell, gdim, s_ogx2, s_ogy2);
                    int sub = (int)(xorshift64(s_rng) % 10ULL);
                    float sp = zero_t_mode ? (step_p * (1.0f - 0.875f * (float)mv / (float)moves_per_block)) : step_p;
                    if (sub < 4) {
                        // Opposite push
                        float dx = rand_sym(s_rng) * sp * 0.85f;
                        float dy = rand_sym(s_rng) * sp * 0.85f;
                        s_nx = s_ox + dx; s_ny = s_oy + dy; s_na = sa[i];
                        s_nx2 = s_ox2 - dx; s_ny2 = s_oy2 - dy; s_na2 = sa[j];
                    } else if (sub < 7) {
                        // Angle swap
                        s_nx = s_ox + rand_sym(s_rng) * sp * 0.35f;
                        s_ny = s_oy + rand_sym(s_rng) * sp * 0.35f;
                        s_na = sa[j];
                        s_nx2 = s_ox2 + rand_sym(s_rng) * sp * 0.35f;
                        s_ny2 = s_oy2 + rand_sym(s_rng) * sp * 0.35f;
                        s_na2 = sa[i];
                    } else {
                        // Position swap (keep angles)
                        s_nx = s_ox2; s_ny = s_oy2; s_na = sa[i];
                        s_nx2 = s_ox; s_ny2 = s_oy; s_na2 = sa[j];
                    }
                    __sincosf(s_na, &s_nsin, &s_ncos);
                    __sincosf(s_na2, &s_nsin2, &s_ncos2);
                    float r1 = 0.5f * side * (fabsf(s_ncos) + fabsf(s_nsin));
                    float r2 = 0.5f * side * (fabsf(s_ncos2) + fabsf(s_nsin2));
                    s_nx = fminf(fmaxf(s_nx, r1 - 0.04f), L - r1 + 0.04f);
                    s_ny = fminf(fmaxf(s_ny, r1 - 0.04f), L - r1 + 0.04f);
                    s_nx2 = fminf(fmaxf(s_nx2, r2 - 0.04f), L - r2 + 0.04f);
                    s_ny2 = fminf(fmaxf(s_ny2, r2 - 0.04f), L - r2 + 0.04f);
                    s_nc = cell_xy(s_nx, s_ny, inv_cell, gdim, s_ngx, s_ngy);
                    s_nc2 = cell_xy(s_nx2, s_ny2, inv_cell, gdim, s_ngx2, s_ngy2);
                    s_we_o = wall_e_l1(s_ox, s_oy, s_ocos, s_osin, L, side);
                    s_we_n = wall_e_l1(s_nx, s_ny, s_ncos, s_nsin, L, side);
                    s_we_o2 = wall_e_l1(s_ox2, s_oy2, s_ocos2, s_osin2, L, side);
                    s_we_n2 = wall_e_l1(s_nx2, s_ny2, s_ncos2, s_nsin2, L, side);
                }
            }
        }
        __syncwarp();

        int kind = s_kind;
        if (kind != 3) {
            int i = s_i;
            float dE_pair, nei_pair;
            eval_single_warp(
                tid, gdim, s_ogx, s_ogy, s_ngx, s_ngy, i, -1,
                s_ox, s_oy, s_ocos, s_osin, s_nx, s_ny, s_ncos, s_nsin,
                side, sx, sy, sc, ss, g_head, g_next, dE_pair, nei_pair
            );
            int accept = 0;
            if (tid == 0) {
                float dE = dE_pair + (s_we_n - s_we_o);
                if (dE <= 0.0f) accept = 1;
                else if (!zero_t_mode) {
                    float arg = -dE * inv_T;
                    if (arg > -22.0f && rand_u01(s_rng) < __expf(arg)) accept = 1;
                }
                if (accept) s_E = fmaxf(0.0f, s_E + dE);
            }
            accept = __shfl_sync(0xffffffff, accept, 0);
            if (accept) {
                update_sq_e_warp(
                    tid, gdim, s_ogx, s_ogy, s_ngx, s_ngy, i, -1,
                    s_ox, s_oy, s_ocos, s_osin, s_nx, s_ny, s_ncos, s_nsin,
                    side, sx, sy, sc, ss, g_head, g_next, sq_e
                );
                if (tid == 0) {
                    sx[i] = s_nx; sy[i] = s_ny; sa[i] = s_na; sc[i] = s_ncos; ss[i] = s_nsin;
                    sq_e[i] = nei_pair + s_we_n;
                    if (s_oc != s_nc) {
                        grid_remove(i, g_head, g_next, g_prev, g_cell);
                        grid_insert(i, s_nc, g_head, g_next, g_prev, g_cell);
                    }
                    s_la[kind]++;
                }
                acc_total++;
                since_resync++;
            }
            __syncwarp();
        } else if (s_j >= 0) {
            int i = s_i, j = s_j;
            float dE1, nei1, dE2, nei2;
            eval_single_warp(
                tid, gdim, s_ogx, s_ogy, s_ngx, s_ngy, i, j,
                s_ox, s_oy, s_ocos, s_osin, s_nx, s_ny, s_ncos, s_nsin,
                side, sx, sy, sc, ss, g_head, g_next, dE1, nei1
            );
            eval_single_warp(
                tid, gdim, s_ogx2, s_ogy2, s_ngx2, s_ngy2, i, j,
                s_ox2, s_oy2, s_ocos2, s_osin2, s_nx2, s_ny2, s_ncos2, s_nsin2,
                side, sx, sy, sc, ss, g_head, g_next, dE2, nei2
            );
            int accept = 0;
            float ov_ij_n = 0.0f;
            if (tid == 0) {
                float ov_ij_o = sat_ov_dev(s_ox, s_oy, s_ocos, s_osin, s_ox2, s_oy2, s_ocos2, s_osin2, side);
                ov_ij_n = sat_ov_dev(s_nx, s_ny, s_ncos, s_nsin, s_nx2, s_ny2, s_ncos2, s_nsin2, side);
                float dE = dE1 + dE2 + (ov_ij_n - ov_ij_o) + (s_we_n - s_we_o) + (s_we_n2 - s_we_o2);
                if (dE <= 0.0f) accept = 1;
                else if (!zero_t_mode) {
                    float arg = -dE * inv_T;
                    if (arg > -22.0f && rand_u01(s_rng) < __expf(arg)) accept = 1;
                }
                if (accept) s_E = fmaxf(0.0f, s_E + dE);
            }
            accept = __shfl_sync(0xffffffff, accept, 0);
            if (accept) {
                update_sq_e_warp(
                    tid, gdim, s_ogx, s_ogy, s_ngx, s_ngy, i, j,
                    s_ox, s_oy, s_ocos, s_osin, s_nx, s_ny, s_ncos, s_nsin,
                    side, sx, sy, sc, ss, g_head, g_next, sq_e
                );
                update_sq_e_warp(
                    tid, gdim, s_ogx2, s_ogy2, s_ngx2, s_ngy2, i, j,
                    s_ox2, s_oy2, s_ocos2, s_osin2, s_nx2, s_ny2, s_ncos2, s_nsin2,
                    side, sx, sy, sc, ss, g_head, g_next, sq_e
                );
                if (tid == 0) {
                    sx[i] = s_nx; sy[i] = s_ny; sa[i] = s_na; sc[i] = s_ncos; ss[i] = s_nsin;
                    sx[j] = s_nx2; sy[j] = s_ny2; sa[j] = s_na2; sc[j] = s_ncos2; ss[j] = s_nsin2;
                    sq_e[i] = nei1 + ov_ij_n + s_we_n;
                    sq_e[j] = nei2 + ov_ij_n + s_we_n2;
                    if (s_oc != s_nc) {
                        grid_remove(i, g_head, g_next, g_prev, g_cell);
                        grid_insert(i, s_nc, g_head, g_next, g_prev, g_cell);
                    }
                    if (s_oc2 != s_nc2) {
                        grid_remove(j, g_head, g_next, g_prev, g_cell);
                        grid_insert(j, s_nc2, g_head, g_next, g_prev, g_cell);
                    }
                    s_la[3]++;
                }
                acc_total++;
                since_resync++;
            }
            __syncwarp();
        }

        if (since_resync >= 3000) {
            float e_inc = s_E;
            recompute_all_grid(n, L, side, inv_cell, gdim, sx, sy, sc, ss, g_head, g_next, sq_e, s_E, s_max_ov, s_max_wall);
            if (tid == 0) {
                float drift = fabsf(e_inc - s_E);
                if (drift > s_max_drift) s_max_drift = drift;
            }
            since_resync = 0;
        }
    }

    float e_inc_end = s_E;
    recompute_all_grid(n, L, side, inv_cell, gdim, sx, sy, sc, ss, g_head, g_next, sq_e, s_E, s_max_ov, s_max_wall);

    for (int i = tid; i < n; i += WARP_THREADS) {
        d_x[base + i] = sx[i];
        d_y[base + i] = sy[i];
        d_a[base + i] = sa[i];
    }
    if (tid == 0) {
        float drift = fabsf(e_inc_end - s_E);
        if (drift > s_max_drift) s_max_drift = drift;
        d_rng[b] = s_rng;
        d_E[b] = s_E;
        d_max_ov[b] = s_max_ov;
        d_max_wall[b] = s_max_wall;
        if (s_max_drift > d_max_drift[b]) d_max_drift[b] = s_max_drift;
        if (!zero_t_mode) {
            float acc_r = (float)acc_total / (float)moves_per_block;
            float sp = d_step_p[b];
            float sa_s = d_step_a[b];
            if (acc_r < 0.22f) { sp *= 0.85f; sa_s *= 0.85f; }
            else if (acc_r > 0.50f) { sp *= 1.15f; sa_s *= 1.15f; }
            d_step_p[b] = fminf(fmaxf(sp, 0.001f), 0.35f);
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
    n = ni; num_seeds = ns; L_target = lt;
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
    double seconds = 30.0;
    int num_temps = 16;
    float side_clr = 1e-6f;
    int top_k = 32;
    uint64_t seed = 42;
    float l_ratchet = 0.0008f;
    float l_warm = 0.004f;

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
        else if (arg == "--l-warm" && i + 1 < argc) l_warm = (float)atof(argv[++i]);
        else {
            fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
            return 1;
        }
    }
    if (!seeds_path || !out_jsonl) {
        fprintf(stderr, "Usage: gpu_warp_l1_ptsa --seeds <bin> --out-jsonl <path> [--seconds 30] [--temps 16] [--side-clr 1e-6] [--top-k 32] [--seed 42] [--l-ratchet 0.0008] [--l-warm 0.004]\n");
        return 1;
    }

    int n = 0, num_seeds = 0;
    double L_target = 0.0;
    std::vector<SeedMetaHost> meta;
    std::vector<float> seed_x, seed_y, seed_a;
    if (!read_seeds_bin(seeds_path, n, num_seeds, L_target, meta, seed_x, seed_y, seed_a)) return 1;

    int num_blocks = num_seeds * num_temps;
    float side = 1.0f + side_clr;

    // Pinned endpoints for L1 penetration energy (log(400) = 5.99 -> 1.49x initial rung ratio)
    const float T_min = 3.0e-4f;
    const float T_max = 0.12f;
    std::vector<float> ladder(num_temps);
    std::vector<double> d_log_t(std::max(0, num_temps - 1));
    double total_span = log((double)T_max / (double)T_min);
    for (int r = 0; r + 1 < num_temps; ++r) d_log_t[r] = total_span / (double)(num_temps - 1);
    auto rebuild_ladder = [&]() {
        ladder[0] = T_min;
        double acc = log((double)T_min);
        for (int r = 0; r + 1 < num_temps; ++r) {
            acc += d_log_t[r];
            ladder[r + 1] = (float)exp(acc);
        }
        ladder[num_temps - 1] = T_max;
    };
    rebuild_ladder();

    std::vector<float> h_x((size_t)num_blocks * n), h_y((size_t)num_blocks * n), h_a((size_t)num_blocks * n);
    std::vector<float> h_th1(num_blocks), h_th2(num_blocks), h_L(num_blocks);
    std::vector<float> h_temp(num_blocks), h_step_p(num_blocks), h_step_a(num_blocks);
    std::vector<uint64_t> h_rng(num_blocks);
    std::vector<int> h_rung(num_blocks);
    std::vector<float> group_L(num_seeds);
    std::vector<bool> group_is_cur(num_seeds);

    uint64_t sm = seed ^ ((uint64_t)n * 0x517cc1b727220a95ULL);
    for (int s = 0; s < num_seeds; ++s) {
        bool is_cur = (strstr(meta[s].tag, "cur_") != nullptr);
        group_is_cur[s] = is_cur;
        float l_start = is_cur ? (float)L_target : (float)L_target + l_warm;
        float scale = l_start / (float)L_target;
        group_L[s] = l_start;
        for (int r = 0; r < num_temps; ++r) {
            int b = s * num_temps + r;
            size_t dst = (size_t)b * n;
            size_t src = (size_t)s * n;
            for (int i = 0; i < n; ++i) {
                h_x[dst + i] = seed_x[src + i] * scale;
                h_y[dst + i] = seed_y[src + i] * scale;
                h_a[dst + i] = seed_a[src + i];
            }
            h_th1[b] = meta[s].theta1;
            h_th2[b] = meta[s].theta2;
            h_L[b] = l_start;
            h_temp[b] = ladder[r];
            float frac = (num_temps > 1) ? (float)r / (float)(num_temps - 1) : 0.0f;
            h_step_p[b] = 0.008f + 0.14f * frac;
            h_step_a[b] = 0.006f + 0.09f * frac;
            h_rng[b] = splitmix64(sm) | 1ULL;
            h_rung[b] = r;
        }
    }

    float *d_x, *d_y, *d_a, *d_th1, *d_th2, *d_L, *d_temp, *d_step_p, *d_step_a;
    float *d_E, *d_max_ov, *d_max_wall, *d_max_drift;
    uint64_t *d_rng;
    unsigned long long *d_stats_tried, *d_stats_acc;

    size_t sz_sq = (size_t)num_blocks * n * sizeof(float);
    size_t sz_b = (size_t)num_blocks * sizeof(float);
    cudaMalloc(&d_x, sz_sq); cudaMalloc(&d_y, sz_sq); cudaMalloc(&d_a, sz_sq);
    cudaMalloc(&d_th1, sz_b); cudaMalloc(&d_th2, sz_b); cudaMalloc(&d_L, sz_b);
    cudaMalloc(&d_temp, sz_b); cudaMalloc(&d_step_p, sz_b); cudaMalloc(&d_step_a, sz_b);
    cudaMalloc(&d_E, sz_b); cudaMalloc(&d_max_ov, sz_b); cudaMalloc(&d_max_wall, sz_b);
    cudaMalloc(&d_max_drift, sz_b);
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
    cudaMemset(d_max_drift, 0, sz_b);
    cudaMemset(d_stats_tried, 0, 5 * sizeof(unsigned long long));
    cudaMemset(d_stats_acc, 0, 5 * sizeof(unsigned long long));

    std::vector<float> h_E(num_blocks), h_max_ov(num_blocks), h_max_wall(num_blocks), h_drift(num_blocks);
    std::vector<uint64_t> pair_tried(std::max(1, num_temps - 1), 0), pair_acc(std::max(1, num_temps - 1), 0);
    std::vector<ExportCand> saved_snaps;

    const int moves_per_chunk = 12000;
    uint64_t total_moves = 0;
    uint64_t pt_tried = 0, pt_acc = 0;
    int ratchet_cnt = 0;
    int chunks = 0;
    std::vector<int> rung_to_blk(num_temps, -1);

    auto t0 = std::chrono::steady_clock::now();
    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (chunks > 0 && elapsed >= seconds) break;

        warp_l1_ptsa_kernel<<<num_blocks, WARP_THREADS>>>(
            n, moves_per_chunk, side,
            d_x, d_y, d_a, d_th1, d_th2, d_L, d_temp, d_step_p, d_step_a,
            d_rng, d_E, d_max_ov, d_max_wall, d_max_drift, d_stats_tried, d_stats_acc, 0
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

        bool temp_changed = false;
        bool l_changed = false;
        for (int s = 0; s < num_seeds; ++s) {
            std::fill(rung_to_blk.begin(), rung_to_blk.end(), -1);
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
                pair_tried[r]++;
                double u = (double)(splitmix64(sm) >> 11) * (1.0 / (double)(1ULL << 53));
                if (arg >= 0.0f || (arg > -25.0f && u < exp((double)arg))) {
                    std::swap(h_rung[b1], h_rung[b2]);
                    std::swap(h_temp[b1], h_temp[b2]);
                    std::swap(h_step_p[b1], h_step_p[b2]);
                    std::swap(h_step_a[b1], h_step_a[b2]);
                    temp_changed = true;
                    pt_acc++;
                    pair_acc[r]++;
                }
            }

            // Gentle adaptive L_box ratchet when any replica hits max_ov < 0.0006 & wall < 1e-4
            int best_b = -1;
            float best_ov = 1e30f;
            for (int r = 0; r < num_temps; ++r) {
                int b = s * num_temps + r;
                if (h_max_ov[b] < 0.0006f && h_max_wall[b] < 1e-4f && h_max_ov[b] < best_ov) {
                    best_ov = h_max_ov[b];
                    best_b = b;
                }
            }
            if (best_b >= 0) {
                ExportCand snap;
                snap.n = n;
                snap.is_cur = group_is_cur[s];
                snap.x.resize(n); snap.y.resize(n); snap.a.resize(n);
                cudaMemcpy(snap.x.data(), d_x + (size_t)best_b * n, n * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(snap.y.data(), d_y + (size_t)best_b * n, n * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(snap.a.data(), d_a + (size_t)best_b * n, n * sizeof(float), cudaMemcpyDeviceToHost);
                eval_host_f64(n, snap.x.data(), snap.y.data(), snap.a.data(), snap.L_est, snap.max_ov);
                snap.energy = h_E[best_b];
                snap.source = std::string("rt_") + meta[s].tag;
                saved_snaps.push_back(std::move(snap));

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
                        for (int i = 0; i < n; ++i) { tx[i] *= scale; ty[i] *= scale; }
                        cudaMemcpy(d_x + (size_t)b * n, tx.data(), n * sizeof(float), cudaMemcpyHostToDevice);
                        cudaMemcpy(d_y + (size_t)b * n, ty.data(), n * sizeof(float), cudaMemcpyHostToDevice);
                        h_L[b] = new_L;
                    }
                    l_changed = true;
                    ratchet_cnt++;
                }
            }
        }

        // Online-calibrated pinned-endpoint temperature ladder every 5 chunks
        if (chunks % 5 == 0 && num_temps >= 3) {
            double sum_d = 0.0;
            for (int r = 0; r + 1 < num_temps; ++r) {
                double ar = pair_tried[r] > 0 ? (double)pair_acc[r] / (double)pair_tried[r] : 0.35;
                if (ar < 0.25) d_log_t[r] *= 0.78;
                else if (ar > 0.48) d_log_t[r] *= 1.22;
                d_log_t[r] = std::min(1.8, std::max(0.03, d_log_t[r]));
                sum_d += d_log_t[r];
                pair_tried[r] = 0;
                pair_acc[r] = 0;
            }
            double renorm = total_span / sum_d;
            for (int r = 0; r + 1 < num_temps; ++r) d_log_t[r] *= renorm;
            rebuild_ladder();
            for (int b = 0; b < num_blocks; ++b) h_temp[b] = ladder[h_rung[b]];
            temp_changed = true;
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

    // Final Zero-T L1 Quench (40,000 moves/block, decaying 0.004 -> 0.0005)
    warp_l1_ptsa_kernel<<<num_blocks, WARP_THREADS>>>(
        n, 40000, side,
        d_x, d_y, d_a, d_th1, d_th2, d_L, d_temp, d_step_p, d_step_a,
        d_rng, d_E, d_max_ov, d_max_wall, d_max_drift, d_stats_tried, d_stats_acc, 1
    );
    cudaDeviceSynchronize();
    total_moves += (uint64_t)num_blocks * 40000ULL;

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    cudaMemcpy(h_x.data(), d_x, sz_sq, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_y.data(), d_y, sz_sq, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_a.data(), d_a, sz_sq, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_E.data(), d_E, sz_b, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_drift.data(), d_max_drift, sz_b, cudaMemcpyDeviceToHost);
    unsigned long long h_st[5], h_sa[5];
    cudaMemcpy(h_st, d_stats_tried, 5 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sa, d_stats_acc, 5 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    float max_drift = 0.0f;
    for (int b = 0; b < num_blocks; ++b) if (h_drift[b] > max_drift) max_drift = h_drift[b];

    std::vector<ExportCand> pool_cur, pool_nc;
    for (auto &snap : saved_snaps) {
        if (snap.is_cur) pool_cur.push_back(std::move(snap));
        else pool_nc.push_back(std::move(snap));
    }

    double global_min_ov = 1e30, global_best_E = 1e30;
    double nc_min_ov = 1e30;
    std::string best_tag, nc_best_tag;

    for (int s = 0; s < num_seeds; ++s) {
        int best_b = s * num_temps;
        for (int r = 1; r < num_temps; ++r) {
            int b = s * num_temps + r;
            if (h_E[b] < h_E[best_b]) best_b = b;
        }
        ExportCand c;
        c.n = n;
        c.is_cur = group_is_cur[s];
        c.x.assign(h_x.begin() + (size_t)best_b * n, h_x.begin() + (size_t)(best_b + 1) * n);
        c.y.assign(h_y.begin() + (size_t)best_b * n, h_y.begin() + (size_t)(best_b + 1) * n);
        c.a.assign(h_a.begin() + (size_t)best_b * n, h_a.begin() + (size_t)(best_b + 1) * n);
        eval_host_f64(n, c.x.data(), c.y.data(), c.a.data(), c.L_est, c.max_ov);
        c.energy = h_E[best_b];
        c.source = meta[s].tag;
        if (c.energy < global_best_E) global_best_E = c.energy;
        if (c.is_cur) pool_cur.push_back(std::move(c));
        else pool_nc.push_back(std::move(c));
    }

    auto rank_cmp = [](const ExportCand &a, const ExportCand &b) {
        bool fa = (a.max_ov < 0.015);
        bool fb = (b.max_ov < 0.015);
        if (fa != fb) return fa > fb;
        double sa = a.L_est + 4.0 * a.max_ov;
        double sb = b.L_est + 4.0 * b.max_ov;
        return sa < sb;
    };
    std::sort(pool_cur.begin(), pool_cur.end(), rank_cmp);
    std::sort(pool_nc.begin(), pool_nc.end(), rank_cmp);

    for (const auto &c : pool_nc) {
        if (c.max_ov < nc_min_ov) { nc_min_ov = c.max_ov; nc_best_tag = c.source; }
        if (c.max_ov < global_min_ov) { global_min_ov = c.max_ov; best_tag = c.source; }
    }
    for (const auto &c : pool_cur) {
        if (c.max_ov < global_min_ov) { global_min_ov = c.max_ov; best_tag = c.source; }
    }

    // Guarantee at least 24 non-cur candidates inside top_k (default 32)
    int want_nc = std::min((int)pool_nc.size(), std::min(top_k, std::max(24, top_k - 8)));
    int want_cur = std::min((int)pool_cur.size(), top_k - want_nc);
    std::vector<ExportCand> emitted;
    for (int i = 0; i < want_nc; ++i) emitted.push_back(std::move(pool_nc[i]));
    for (int i = 0; i < want_cur; ++i) emitted.push_back(std::move(pool_cur[i]));
    std::sort(emitted.begin(), emitted.end(), rank_cmp);

    FILE *out = fopen(out_jsonl, "w");
    if (!out) { fprintf(stderr, "Cannot write %s\n", out_jsonl); return 1; }
    for (const auto &c : emitted) {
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
    printf("gpu_warp_l1_ptsa GPU=%s n=%d seeds=%d temps=%d blocks=%d chunks=%d dt=%.2fs rate=%.2fMmv/s pt_acc=%.1f%% ratchets=%d drift=%.2e min_ov=%.6f (%s) nc_ov=%.6f (%s) best_E=%.6f emit=%d\n",
           prop.name, n, num_seeds, num_temps, num_blocks, chunks, dt, mmvs, pt_rate, ratchet_cnt,
           max_drift, global_min_ov, best_tag.c_str(), nc_min_ov, nc_best_tag.c_str(), global_best_E, (int)emitted.size());
    const char *mnames[5] = {"stress", "unif", "flip", "pair", "tele"};
    printf("  move_acc:");
    for (int k = 0; k < 5; ++k) {
        double r = h_st[k] > 0 ? 100.0 * (double)h_sa[k] / (double)h_st[k] : 0.0;
        printf(" %s=%.1f%%", mnames[k], r);
    }
    printf("\n");

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_a);
    cudaFree(d_th1); cudaFree(d_th2); cudaFree(d_L);
    cudaFree(d_temp); cudaFree(d_step_p); cudaFree(d_step_a);
    cudaFree(d_E); cudaFree(d_max_ov); cudaFree(d_max_wall); cudaFree(d_max_drift);
    cudaFree(d_rng); cudaFree(d_stats_tried); cudaFree(d_stats_acc);
    return 0;
}
