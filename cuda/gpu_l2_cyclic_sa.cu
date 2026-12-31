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
    if (dx * dx + dy * dy >= 2.0f * side * side) return 0.0f;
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
        if (ce > best_e) { best_e = ce; best_i = cand; }
    }
    return best_i;
}

__device__ __forceinline__ void eval_single_local(
    int gdim, int ogx, int ogy, int ngx, int ngy,
    int skip1, int skip2,
    float ox, float oy, float oc, float os,
    float nx, float ny, float nc, float ns,
    float side,
    const float4 *xycs,
    const int16_t *g_head, const int16_t *g_next,
    float &dE_out, float &new_ei_out
) {
    float dE = 0.0f;
    float nei = 0.0f;
    if (ogx == ngx && ogy == ngy) {
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = ogy + dy;
            if (cy < 0 || cy >= gdim) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = ogx + dx;
                if (cx < 0 || cx >= gdim) continue;
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float4 q = xycs[k];
                        float oo = sat_ov_dev(ox, oy, oc, os, q.x, q.y, q.z, q.w, side);
                        float on = sat_ov_dev(nx, ny, nc, ns, q.x, q.y, q.z, q.w, side);
                        dE += (on - oo);
                        nei += on;
                    }
                    k = (int)g_next[k];
                }
            }
        }
    } else {
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = ogy + dy;
            if (cy < 0 || cy >= gdim) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = ogx + dx;
                if (cx < 0 || cx >= gdim) continue;
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float4 q = xycs[k];
                        dE -= sat_ov_dev(ox, oy, oc, os, q.x, q.y, q.z, q.w, side);
                    }
                    k = (int)g_next[k];
                }
            }
        }
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = ngy + dy;
            if (cy < 0 || cy >= gdim) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = ngx + dx;
                if (cx < 0 || cx >= gdim) continue;
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float4 q = xycs[k];
                        float on = sat_ov_dev(nx, ny, nc, ns, q.x, q.y, q.z, q.w, side);
                        dE += on;
                        nei += on;
                    }
                    k = (int)g_next[k];
                }
            }
        }
    }
    dE_out = dE;
    new_ei_out = nei;
}

__device__ __forceinline__ void update_sq_e_local(
    int gdim, int ogx, int ogy, int ngx, int ngy,
    int skip1, int skip2,
    float ox, float oy, float oc, float os,
    float nx, float ny, float nc, float ns,
    float side,
    const float4 *xycs,
    const int16_t *g_head, const int16_t *g_next,
    float *sq_e
) {
    if (ogx == ngx && ogy == ngy) {
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = ogy + dy;
            if (cy < 0 || cy >= gdim) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = ogx + dx;
                if (cx < 0 || cx >= gdim) continue;
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float4 q = xycs[k];
                        float oo = sat_ov_dev(ox, oy, oc, os, q.x, q.y, q.z, q.w, side);
                        float on = sat_ov_dev(nx, ny, nc, ns, q.x, q.y, q.z, q.w, side);
                        if (oo > 0.0f || on > 0.0f) sq_e[k] = fmaxf(0.0f, sq_e[k] + (on - oo));
                    }
                    k = (int)g_next[k];
                }
            }
        }
    } else {
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = ogy + dy;
            if (cy < 0 || cy >= gdim) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = ogx + dx;
                if (cx < 0 || cx >= gdim) continue;
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float4 q = xycs[k];
                        float oo = sat_ov_dev(ox, oy, oc, os, q.x, q.y, q.z, q.w, side);
                        if (oo > 0.0f) sq_e[k] = fmaxf(0.0f, sq_e[k] - oo);
                    }
                    k = (int)g_next[k];
                }
            }
        }
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = ngy + dy;
            if (cy < 0 || cy >= gdim) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = ngx + dx;
                if (cx < 0 || cx >= gdim) continue;
                int k = (int)g_head[cy * gdim + cx];
                while (k >= 0) {
                    if (k != skip1 && k != skip2) {
                        float4 q = xycs[k];
                        float on = sat_ov_dev(nx, ny, nc, ns, q.x, q.y, q.z, q.w, side);
                        if (on > 0.0f) sq_e[k] += on;
                    }
                    k = (int)g_next[k];
                }
            }
        }
    }
}

__device__ void recompute_all_rep(
    int n, float L, float side, float inv_cell, int gdim,
    const float4 *xycs, const int16_t *g_head, const int16_t *g_next,
    float *sq_e, float &e_ov_out, float &e_wall_out, float &max_ov_out, float &ext_l_out
) {
    float sum_ov = 0.0f;
    float sum_w = 0.0f;
    float mov = 0.0f;
    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
    for (int i = 0; i < n; ++i) {
        float4 qi = xycs[i];
        float r = 0.5f * side * (fabsf(qi.z) + fabsf(qi.w));
        min_x = fminf(min_x, qi.x - r);
        max_x = fmaxf(max_x, qi.x + r);
        min_y = fminf(min_y, qi.y - r);
        max_y = fmaxf(max_y, qi.y + r);
        float we = wall_e_l1(qi.x, qi.y, qi.z, qi.w, L, side);
        sum_w += we;
        float ei = we;
        int gx, gy;
        cell_xy(qi.x, qi.y, inv_cell, gdim, gx, gy);
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = gy + dy;
            if (cy < 0 || cy >= gdim) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = gx + dx;
                if (cx < 0 || cx >= gdim) continue;
                int j = (int)g_head[cy * gdim + cx];
                while (j >= 0) {
                    if (j != i) {
                        float4 qj = xycs[j];
                        float ov = sat_ov_dev(qi.x, qi.y, qi.z, qi.w, qj.x, qj.y, qj.z, qj.w, side);
                        if (ov > 0.0f) {
                            ei += ov;
                            if (j > i) sum_ov += ov;
                            if (ov > mov) mov = ov;
                        }
                    }
                    j = (int)g_next[j];
                }
            }
        }
        sq_e[i] = ei;
    }
    e_ov_out = sum_ov;
    e_wall_out = sum_w;
    max_ov_out = mov;
    ext_l_out = fmaxf(max_x - min_x, max_y - min_y);
}

__global__ void init_grid_kernel(
    int total_reps, int n, float inv_cell, int gdim,
    const float4 *d_xycs, int16_t *d_head, int16_t *d_next, int16_t *d_prev, int16_t *d_cell,
    float *d_sq_e, float *d_L, float *d_E_ov, float *d_E_wall, float *d_max_ov, float side
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= total_reps) return;
    const float4 *xycs = d_xycs + (size_t)r * n;
    int16_t *g_head = d_head + (size_t)r * GRID_CELLS;
    int16_t *g_next = d_next + (size_t)r * n;
    int16_t *g_prev = d_prev + (size_t)r * n;
    int16_t *g_cell = d_cell + (size_t)r * n;
    float *sq_e = d_sq_e + (size_t)r * n;

    for (int c = 0; c < GRID_CELLS; ++c) g_head[c] = -1;
    for (int i = 0; i < n; ++i) {
        int gx, gy;
        int c = cell_xy(xycs[i].x, xycs[i].y, inv_cell, gdim, gx, gy);
        grid_insert(i, c, g_head, g_next, g_prev, g_cell);
    }
    float e_ov, e_w, mov, ext_l;
    recompute_all_rep(n, d_L[r], side, inv_cell, gdim, xycs, g_head, g_next, sq_e, e_ov, e_w, mov, ext_l);
    d_E_ov[r] = e_ov;
    d_E_wall[r] = e_w;
    d_max_ov[r] = mov;
}

__global__ void l2_cyclic_sa_kernel(
    int total_reps, int n, int moves_per_thread,
    float side, float inv_cell, int gdim, float L_min_bound, float L_cap,
    float4 *d_xycs, float *d_a, float *d_sq_e,
    int16_t *d_head, int16_t *d_next, int16_t *d_prev, int16_t *d_cell,
    const float *d_th1, const float *d_th2,
    float *d_L, float *d_temp, float *d_lambda,
    float *d_step_p, float *d_step_a, float *d_step_l,
    uint64_t *d_rng,
    float *d_E_ov, float *d_E_wall, float *d_max_ov, float *d_max_drift,
    // Best low-L snapshot buffer per replica (only updated when max_ov < 0.008)
    float4 *d_best_xycs, float *d_best_a, float *d_best_L, float *d_best_ov, float *d_best_score,
    unsigned long long *d_stats_tried, unsigned long long *d_stats_acc,
    int zero_t_mode
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= total_reps) return;

    float4 *xycs = d_xycs + (size_t)r * n;
    float *ang = d_a + (size_t)r * n;
    float *sq_e = d_sq_e + (size_t)r * n;
    int16_t *g_head = d_head + (size_t)r * GRID_CELLS;
    int16_t *g_next = d_next + (size_t)r * n;
    int16_t *g_prev = d_prev + (size_t)r * n;
    int16_t *g_cell = d_cell + (size_t)r * n;

    uint64_t rng = d_rng[r];
    float L = d_L[r];
    float T = zero_t_mode ? 0.0f : d_temp[r];
    float inv_T = T > 1e-12f ? 1.0f / T : 1e12f;
    float lam = d_lambda[r];
    float step_p = zero_t_mode ? 0.004f : d_step_p[r];
    float step_a = zero_t_mode ? 0.003f : d_step_a[r];
    float step_l = zero_t_mode ? 0.0008f : d_step_l[r];
    float th1 = d_th1[r];
    float th2 = d_th2[r];
    float e_ov = d_E_ov[r];
    float e_wall = d_E_wall[r];
    float max_drift = d_max_drift[r];

    unsigned long long lt[6] = {0,0,0,0,0,0};
    unsigned long long la[6] = {0,0,0,0,0,0};
    int acc_total = 0;
    int since_resync = 0;

    for (int mv = 0; mv < moves_per_thread; ++mv) {
        int kind;
        if ((mv & 127) == 127) {
            kind = 5; // synchronized across warp -> ZERO warp divergence on O(n) box resize!
        } else {
            int pk = (int)(xorshift64(rng) % 990ULL);
            if (zero_t_mode) {
                if (pk < 580) kind = 0;
                else if (pk < 840) kind = 1;
                else kind = 3;
            } else {
                if (pk < 400) kind = 0;
                else if (pk < 620) kind = 1;
                else if (pk < 760) kind = 2;
                else if (pk < 910) kind = 3;
                else kind = 4;
            }
        }
        lt[kind]++;

        if (kind == 5) {
            // Continuous box-resize move L -> L'
            float sl = zero_t_mode ? (step_l * (1.0f - 0.875f * (float)mv / (float)moves_per_thread)) : step_l;
            float nL = fminf(fmaxf(L + rand_sym(rng) * sl, L_min_bound), L_cap);
            if (fabsf(nL - L) > 1e-7f) {
                float nw = 0.0f;
                for (int i = 0; i < n; ++i) {
                    float4 q = xycs[i];
                    nw += wall_e_l1(q.x, q.y, q.z, q.w, nL, side);
                }
                float dE = (nw - e_wall) + lam * (nL - L);
                bool acc = (dE <= 0.0f);
                if (!acc && !zero_t_mode) {
                    float arg = -dE * inv_T;
                    if (arg > -22.0f && rand_u01(rng) < __expf(arg)) acc = true;
                }
                if (acc) {
                    L = nL;
                    e_wall = nw;
                    la[5]++;
                    acc_total++;
                    since_resync += 40;
                }
            }
        } else if (kind != 3) {
            int i = (kind == 1) ? (int)(xorshift64(rng) % (uint64_t)n) : pick_stressed(n, sq_e, rng);
            float4 qi = xycs[i];
            float ai = ang[i];
            int ogx, ogy;
            int oc = cell_xy(qi.x, qi.y, inv_cell, gdim, ogx, ogy);
            float nx, ny, na;
            if (kind == 2) {
                int ch = (int)(xorshift64(rng) % 7ULL);
                na = (ch == 1) ? th1 : (ch == 2 ? -th1 : (ch == 3 ? th2 : (ch == 4 ? -th2 : (ch == 5 ? QRTR_PI_F : (ch == 6 ? -QRTR_PI_F : 0.0f)))));
                na = wrap_pi4(na);
                nx = qi.x + rand_sym(rng) * 0.20f;
                ny = qi.y + rand_sym(rng) * 0.20f;
            } else if (kind == 4) {
                int best_cnt = 10000;
                float bx = 0.5f * L, by = 0.5f * L;
                for (int tr = 0; tr < 4; ++tr) {
                    float tx = 0.5f + rand_u01(rng) * fmaxf(0.1f, L - 1.0f);
                    float ty = 0.5f + rand_u01(rng) * fmaxf(0.1f, L - 1.0f);
                    int cgx, cgy;
                    int cc = cell_xy(tx, ty, inv_cell, gdim, cgx, cgy);
                    int cnt = 0;
                    for (int q = (int)g_head[cc]; q >= 0 && cnt < 10; q = (int)g_next[q]) cnt++;
                    if (cnt < best_cnt) { best_cnt = cnt; bx = tx; by = ty; }
                }
                nx = bx; ny = by;
                int ch = (int)(xorshift64(rng) % 7ULL);
                na = (ch == 1) ? th1 : (ch == 2 ? -th1 : (ch == 3 ? th2 : (ch == 4 ? -th2 : (ch == 5 ? QRTR_PI_F : (ch == 6 ? -QRTR_PI_F : 0.0f)))));
                na = wrap_pi4(na);
            } else {
                float sp = step_p;
                float sa_s = step_a;
                if (zero_t_mode) {
                    float decay = 1.0f - 0.90f * (float)mv / (float)moves_per_thread;
                    sp *= decay; sa_s *= decay;
                }
                nx = qi.x + rand_sym(rng) * sp;
                ny = qi.y + rand_sym(rng) * sp;
                na = wrap_pi4(ai + rand_sym(rng) * sa_s);
            }
            float ns, nc;
            __sincosf(na, &ns, &nc);
            float rn = 0.5f * side * (fabsf(nc) + fabsf(ns));
            nx = fminf(fmaxf(nx, rn - 0.05f), L - rn + 0.05f);
            ny = fminf(fmaxf(ny, rn - 0.05f), L - rn + 0.05f);
            int ngx, ngy;
            int ncell = cell_xy(nx, ny, inv_cell, gdim, ngx, ngy);
            float we_o = wall_e_l1(qi.x, qi.y, qi.z, qi.w, L, side);
            float we_n = wall_e_l1(nx, ny, nc, ns, L, side);
            float dE_ov, nei;
            eval_single_local(gdim, ogx, ogy, ngx, ngy, i, -1, qi.x, qi.y, qi.z, qi.w, nx, ny, nc, ns, side, xycs, g_head, g_next, dE_ov, nei);
            float dE = dE_ov + (we_n - we_o);
            bool acc = (dE <= 0.0f);
            if (!acc && !zero_t_mode) {
                float arg = -dE * inv_T;
                if (arg > -22.0f && rand_u01(rng) < __expf(arg)) acc = true;
            }
            if (acc) {
                update_sq_e_local(gdim, ogx, ogy, ngx, ngy, i, -1, qi.x, qi.y, qi.z, qi.w, nx, ny, nc, ns, side, xycs, g_head, g_next, sq_e);
                xycs[i] = make_float4(nx, ny, nc, ns);
                ang[i] = na;
                sq_e[i] = nei + we_n;
                if (oc != ncell) {
                    grid_remove(i, g_head, g_next, g_prev, g_cell);
                    grid_insert(i, ncell, g_head, g_next, g_prev, g_cell);
                }
                e_ov = fmaxf(0.0f, e_ov + dE_ov);
                e_wall = fmaxf(0.0f, e_wall + (we_n - we_o));
                la[kind]++;
                acc_total++;
                since_resync++;
            }
        } else {
            // Kind 3: nearby 2-square push / angle-swap / position-swap
            int i = pick_stressed(n, sq_e, rng);
            float4 qi = xycs[i];
            int ogx, ogy;
            int oc = cell_xy(qi.x, qi.y, inv_cell, gdim, ogx, ogy);
            int j = -1, seen = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                int cy = ogy + dy;
                if (cy < 0 || cy >= gdim) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int cx = ogx + dx;
                    if (cx < 0 || cx >= gdim) continue;
                    int c = (int)g_head[cy * gdim + cx];
                    while (c >= 0) {
                        if (c != i) {
                            float4 qc = xycs[c];
                            float ddx = qc.x - qi.x, ddy = qc.y - qi.y;
                            if (ddx * ddx + ddy * ddy < 2.6f) {
                                seen++;
                                if ((int)(xorshift64(rng) % (uint64_t)seen) == 0) j = c;
                            }
                        }
                        c = (int)g_next[c];
                    }
                }
            }
            if (j >= 0) {
                float4 qj = xycs[j];
                float ai = ang[i], aj = ang[j];
                int ogx2, ogy2;
                int oc2 = cell_xy(qj.x, qj.y, inv_cell, gdim, ogx2, ogy2);
                int sub = (int)(xorshift64(rng) % 10ULL);
                float sp = zero_t_mode ? (step_p * (1.0f - 0.90f * (float)mv / (float)moves_per_thread)) : step_p;
                float nx, ny, na, nx2, ny2, na2;
                if (sub < 4) {
                    float dx = rand_sym(rng) * sp * 0.85f;
                    float dy = rand_sym(rng) * sp * 0.85f;
                    nx = qi.x + dx; ny = qi.y + dy; na = ai;
                    nx2 = qj.x - dx; ny2 = qj.y - dy; na2 = aj;
                } else if (sub < 7) {
                    nx = qi.x + rand_sym(rng) * sp * 0.35f; ny = qi.y + rand_sym(rng) * sp * 0.35f; na = aj;
                    nx2 = qj.x + rand_sym(rng) * sp * 0.35f; ny2 = qj.y + rand_sym(rng) * sp * 0.35f; na2 = ai;
                } else {
                    nx = qj.x; ny = qj.y; na = ai;
                    nx2 = qi.x; ny2 = qi.y; na2 = aj;
                }
                float ns, nc, ns2, nc2;
                __sincosf(na, &ns, &nc);
                __sincosf(na2, &ns2, &nc2);
                float r1 = 0.5f * side * (fabsf(nc) + fabsf(ns));
                float r2 = 0.5f * side * (fabsf(nc2) + fabsf(ns2));
                nx = fminf(fmaxf(nx, r1 - 0.05f), L - r1 + 0.05f);
                ny = fminf(fmaxf(ny, r1 - 0.05f), L - r1 + 0.05f);
                nx2 = fminf(fmaxf(nx2, r2 - 0.05f), L - r2 + 0.05f);
                ny2 = fminf(fmaxf(ny2, r2 - 0.05f), L - r2 + 0.05f);
                int ngx, ngy, ngx2, ngy2;
                int ncell = cell_xy(nx, ny, inv_cell, gdim, ngx, ngy);
                int ncell2 = cell_xy(nx2, ny2, inv_cell, gdim, ngx2, ngy2);
                float we_o1 = wall_e_l1(qi.x, qi.y, qi.z, qi.w, L, side);
                float we_n1 = wall_e_l1(nx, ny, nc, ns, L, side);
                float we_o2 = wall_e_l1(qj.x, qj.y, qj.z, qj.w, L, side);
                float we_n2 = wall_e_l1(nx2, ny2, nc2, ns2, L, side);
                float dE1, nei1, dE2, nei2;
                eval_single_local(gdim, ogx, ogy, ngx, ngy, i, j, qi.x, qi.y, qi.z, qi.w, nx, ny, nc, ns, side, xycs, g_head, g_next, dE1, nei1);
                eval_single_local(gdim, ogx2, ogy2, ngx2, ngy2, i, j, qj.x, qj.y, qj.z, qj.w, nx2, ny2, nc2, ns2, side, xycs, g_head, g_next, dE2, nei2);
                float ov_ij_o = sat_ov_dev(qi.x, qi.y, qi.z, qi.w, qj.x, qj.y, qj.z, qj.w, side);
                float ov_ij_n = sat_ov_dev(nx, ny, nc, ns, nx2, ny2, nc2, ns2, side);
                float dE_ov = dE1 + dE2 + (ov_ij_n - ov_ij_o);
                float dE_w = (we_n1 - we_o1) + (we_n2 - we_o2);
                float dE = dE_ov + dE_w;
                bool acc = (dE <= 0.0f);
                if (!acc && !zero_t_mode) {
                    float arg = -dE * inv_T;
                    if (arg > -22.0f && rand_u01(rng) < __expf(arg)) acc = true;
                }
                if (acc) {
                    update_sq_e_local(gdim, ogx, ogy, ngx, ngy, i, j, qi.x, qi.y, qi.z, qi.w, nx, ny, nc, ns, side, xycs, g_head, g_next, sq_e);
                    update_sq_e_local(gdim, ogx2, ogy2, ngx2, ngy2, i, j, qj.x, qj.y, qj.z, qj.w, nx2, ny2, nc2, ns2, side, xycs, g_head, g_next, sq_e);
                    xycs[i] = make_float4(nx, ny, nc, ns); ang[i] = na;
                    xycs[j] = make_float4(nx2, ny2, nc2, ns2); ang[j] = na2;
                    sq_e[i] = nei1 + ov_ij_n + we_n1;
                    sq_e[j] = nei2 + ov_ij_n + we_n2;
                    if (oc != ncell) {
                        grid_remove(i, g_head, g_next, g_prev, g_cell);
                        grid_insert(i, ncell, g_head, g_next, g_prev, g_cell);
                    }
                    if (oc2 != ncell2) {
                        grid_remove(j, g_head, g_next, g_prev, g_cell);
                        grid_insert(j, ncell2, g_head, g_next, g_prev, g_cell);
                    }
                    e_ov = fmaxf(0.0f, e_ov + dE_ov);
                    e_wall = fmaxf(0.0f, e_wall + dE_w);
                    la[3]++;
                    acc_total++;
                    since_resync++;
                }
            }
        }

        if (((mv + 1) % 3000) == 0) {
            float e_inc = e_ov + e_wall;
            float mov, ext_l;
            recompute_all_rep(n, L, side, inv_cell, gdim, xycs, g_head, g_next, sq_e, e_ov, e_wall, mov, ext_l);
            float drift = fabsf(e_inc - (e_ov + e_wall));
            if (drift > max_drift) max_drift = drift;
            if (e_ov < 1e-5f && e_wall < 1e-5f && ext_l + 1e-5f < L) {
                L = fmaxf(L_min_bound, ext_l + 1e-5f);
            }
        }
    }

    float mov, ext_l;
    recompute_all_rep(n, L, side, inv_cell, gdim, xycs, g_head, g_next, sq_e, e_ov, e_wall, mov, ext_l);
    if (e_ov < 1e-5f && e_wall < 1e-5f && ext_l + 1e-5f < L) {
        L = fmaxf(L_min_bound, ext_l + 1e-5f);
    }

    // Update best low-L snapshot if max_ov < 0.008
    if (mov < 0.008f) {
        float sc = ext_l + 4.0f * mov;
        if (sc < d_best_score[r]) {
            d_best_score[r] = sc;
            d_best_L[r] = ext_l;
            d_best_ov[r] = mov;
            float4 *bxy = d_best_xycs + (size_t)r * n;
            float *ba = d_best_a + (size_t)r * n;
            for (int i = 0; i < n; ++i) { bxy[i] = xycs[i]; ba[i] = ang[i]; }
        }
    }

    d_rng[r] = rng;
    d_L[r] = L;
    d_E_ov[r] = e_ov;
    d_E_wall[r] = e_wall;
    d_max_ov[r] = mov;
    d_max_drift[r] = max_drift;

    if (!zero_t_mode) {
        float acc_r = (float)acc_total / (float)moves_per_thread;
        if (acc_r < 0.22f) { step_p *= 0.86f; step_a *= 0.86f; step_l *= 0.88f; }
        else if (acc_r > 0.50f) { step_p *= 1.14f; step_a *= 1.14f; step_l *= 1.12f; }
        d_step_p[r] = fminf(fmaxf(step_p, 0.0008f), 0.30f);
        d_step_a[r] = fminf(fmaxf(step_a, 0.0006f), 0.25f);
        d_step_l[r] = fminf(fmaxf(step_l, 0.0002f), 0.008f);
    }
    for (int k = 0; k < 6; ++k) {
        atomicAdd(&d_stats_tried[k], lt[k]);
        atomicAdd(&d_stats_acc[k], la[k]);
    }
}

static double sat_ov_f64(double x1, double y1, double a1, double x2, double y2, double a2, double side) {
    double dx = x2 - x1, dy = y2 - y1;
    if (dx * dx + dy * dy >= 2.0 * side * side) return 0.0;
    double c1 = cos(a1), s1 = sin(a1), c2 = cos(a2), s2 = sin(a2);
    double ext = 0.5 * side * (1.0 + fabs(c1 * c2 + s1 * s2) + fabs(-c1 * s2 + s1 * c2));
    double d1 = fabs(dx * c1 + dy * s1); if (d1 >= ext) return 0.0;
    double d2 = fabs(-dx * s1 + dy * c1); if (d2 >= ext) return 0.0;
    double d3 = fabs(dx * c2 + dy * s2); if (d3 >= ext) return 0.0;
    double d4 = fabs(-dx * s2 + dy * c2); if (d4 >= ext) return 0.0;
    return std::min(std::min(ext - d1, ext - d2), std::min(ext - d3, ext - d4));
}

static void eval_host_f64(int n, const float4 *xycs, const float *a, double &L_out, double &max_ov_out) {
    double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30;
    for (int i = 0; i < n; ++i) {
        double rr = 0.5 * (fabs(cos((double)a[i])) + fabs(sin((double)a[i])));
        min_x = std::min(min_x, (double)xycs[i].x - rr);
        max_x = std::max(max_x, (double)xycs[i].x + rr);
        min_y = std::min(min_y, (double)xycs[i].y - rr);
        max_y = std::max(max_y, (double)xycs[i].y + rr);
    }
    L_out = std::max(max_x - min_x, max_y - min_y);
    double mov = 0.0;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double ov = sat_ov_f64(xycs[i].x, xycs[i].y, a[i], xycs[j].x, xycs[j].y, a[j], 1.0);
            if (ov > mov) mov = ov;
        }
    }
    max_ov_out = mov;
}

static bool read_seeds_bin(
    const char *path, int &n, int &num_seeds, double &L_target,
    std::vector<SeedMetaHost> &meta,
    std::vector<float> &sx, std::vector<float> &sy, std::vector<float> &sa
) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open seeds bin: %s\n", path); return false; }
    int32_t magic = 0, ni = 0, ns = 0;
    double lt = 0.0;
    if (fread(&magic, 4, 1, f) != 1 || magic != SEED_MAGIC ||
        fread(&ni, 4, 1, f) != 1 || fread(&ns, 4, 1, f) != 1 || fread(&lt, 8, 1, f) != 1) {
        fprintf(stderr, "Bad seed header in %s\n", path); fclose(f); return false;
    }
    n = ni; num_seeds = ns; L_target = lt;
    if (n <= 0 || n > MAX_N || num_seeds <= 0) {
        fprintf(stderr, "Invalid seed dims n=%d num_seeds=%d\n", n, num_seeds); fclose(f); return false;
    }
    meta.resize(num_seeds);
    sx.resize((size_t)num_seeds * n); sy.resize((size_t)num_seeds * n); sa.resize((size_t)num_seeds * n);
    for (int s = 0; s < num_seeds; ++s) {
        if (fread(&meta[s].theta1, 4, 1, f) != 1 || fread(&meta[s].theta2, 4, 1, f) != 1 || fread(meta[s].tag, 1, 32, f) != 32) {
            fprintf(stderr, "Truncated seed meta at %d\n", s); fclose(f); return false;
        }
        meta[s].tag[31] = '\0';
        size_t off = (size_t)s * n;
        for (int i = 0; i < n; ++i) {
            float xyz[3];
            if (fread(xyz, 4, 3, f) != 3) { fprintf(stderr, "Truncated seed data\n"); fclose(f); return false; }
            sx[off + i] = xyz[0]; sy[off + i] = xyz[1]; sa[off + i] = xyz[2];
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
    if (ce != cudaSuccess) { fprintf(stderr, "ABORT: cudaSetDevice(0) failed: %s\n", cudaGetErrorString(ce)); return 1; }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    if (!strstr(prop.name, "5060")) { fprintf(stderr, "ABORT: GPU 0 is %s (expected RTX 5060 Ti)\n", prop.name); return 1; }

    const char *seeds_path = nullptr;
    const char *out_jsonl = nullptr;
    double seconds = 30.0;
    int reps_per_seed = 32;
    float side_clr = 1e-6f;
    int top_k = 32;
    uint64_t seed = 42;
    float l_cap_margin = 0.06f;
    int cycles = 3;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--seeds" && i + 1 < argc) seeds_path = argv[++i];
        else if (arg == "--out-jsonl" && i + 1 < argc) out_jsonl = argv[++i];
        else if (arg == "--seconds" && i + 1 < argc) seconds = atof(argv[++i]);
        else if (arg == "--reps-per-seed" && i + 1 < argc) reps_per_seed = atoi(argv[++i]);
        else if (arg == "--side-clr" && i + 1 < argc) side_clr = (float)atof(argv[++i]);
        else if (arg == "--top-k" && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (arg == "--l-cap-margin" && i + 1 < argc) l_cap_margin = (float)atof(argv[++i]);
        else if (arg == "--cycles" && i + 1 < argc) cycles = atoi(argv[++i]);
        else { fprintf(stderr, "Unknown arg: %s\n", arg.c_str()); return 1; }
    }
    if (!seeds_path || !out_jsonl) {
        fprintf(stderr, "Usage: gpu_l2_cyclic_sa --seeds <bin> --out-jsonl <path> [--seconds 30] [--reps-per-seed 32] [--side-clr 1e-6] [--top-k 32] [--seed 42] [--l-cap-margin 0.06] [--cycles 3]\n");
        return 1;
    }

    int n = 0, num_seeds = 0;
    double L_target = 0.0;
    std::vector<SeedMetaHost> meta;
    std::vector<float> seed_x, seed_y, seed_a;
    if (!read_seeds_bin(seeds_path, n, num_seeds, L_target, meta, seed_x, seed_y, seed_a)) return 1;

    int total_reps = num_seeds * reps_per_seed;
    float side = 1.0f + side_clr;
    float L_cap = fminf((float)L_target + l_cap_margin, ceilf((float)L_target) - 0.015f);
    if (L_cap < (float)L_target + 0.01f) L_cap = (float)L_target + 0.01f;
    float L_min_bound = sqrtf((float)n) * 0.99f;
    float cell_size = fmaxf(1.50f, L_cap / (float)(GRID_MAX - 1));
    float inv_cell = 1.0f / cell_size;
    int gdim = min(GRID_MAX, (int)ceilf(L_cap * inv_cell) + 1);

    std::vector<float4> h_xycs((size_t)total_reps * n);
    std::vector<float> h_a((size_t)total_reps * n);
    std::vector<float> h_th1(total_reps), h_th2(total_reps), h_L(total_reps);
    std::vector<float> h_temp(total_reps), h_lambda(total_reps), h_tpeak(total_reps);
    std::vector<float> h_step_p(total_reps), h_step_a(total_reps), h_step_l(total_reps);
    std::vector<uint64_t> h_rng(total_reps);
    std::vector<float> h_best_score(total_reps, 1e30f);
    std::vector<bool> rep_is_cur(total_reps);

    uint64_t sm = seed ^ ((uint64_t)n * 0x517cc1b727220a95ULL);
    for (int s = 0; s < num_seeds; ++s) {
        bool is_cur = (strstr(meta[s].tag, "cur_") != nullptr);
        for (int rl = 0; rl < reps_per_seed; ++rl) {
            int r = s * reps_per_seed + rl;
            rep_is_cur[r] = is_cur;
            float frac = (reps_per_seed > 1) ? (float)rl / (float)(reps_per_seed - 1) : 0.0f;
            float tp = 0.0025f * powf(0.14f / 0.0025f, frac);
            h_tpeak[r] = tp;
            h_temp[r] = tp;
            h_lambda[r] = 0.18f;
            h_L[r] = is_cur ? (float)L_target : fminf(L_cap, (float)L_target + 0.004f + 0.012f * frac);
            float scale = h_L[r] / (float)L_target;
            size_t dst = (size_t)r * n;
            size_t src = (size_t)s * n;
            for (int i = 0; i < n; ++i) {
                float a = wrap_pi4(seed_a[src + i]);
                h_xycs[dst + i] = make_float4(seed_x[src + i] * scale, seed_y[src + i] * scale, cosf(a), sinf(a));
                h_a[dst + i] = a;
            }
            h_th1[r] = meta[s].theta1;
            h_th2[r] = meta[s].theta2;
            h_step_p[r] = 0.008f + 0.09f * frac;
            h_step_a[r] = 0.006f + 0.07f * frac;
            h_step_l[r] = 0.0015f;
            h_rng[r] = splitmix64(sm) | 1ULL;
        }
    }

    float4 *d_xycs, *d_best_xycs;
    float *d_a, *d_sq_e, *d_best_a, *d_best_L, *d_best_ov, *d_best_score;
    int16_t *d_head, *d_next, *d_prev, *d_cell;
    float *d_th1, *d_th2, *d_L, *d_temp, *d_lambda, *d_step_p, *d_step_a, *d_step_l;
    float *d_E_ov, *d_E_wall, *d_max_ov, *d_max_drift;
    uint64_t *d_rng;
    unsigned long long *d_stats_tried, *d_stats_acc;

    size_t sz_n = (size_t)total_reps * n;
    size_t sz_r = (size_t)total_reps;
    cudaMalloc(&d_xycs, sz_n * sizeof(float4));
    cudaMalloc(&d_best_xycs, sz_n * sizeof(float4));
    cudaMalloc(&d_a, sz_n * sizeof(float));
    cudaMalloc(&d_best_a, sz_n * sizeof(float));
    cudaMalloc(&d_sq_e, sz_n * sizeof(float));
    cudaMalloc(&d_head, sz_r * GRID_CELLS * sizeof(int16_t));
    cudaMalloc(&d_next, sz_n * sizeof(int16_t));
    cudaMalloc(&d_prev, sz_n * sizeof(int16_t));
    cudaMalloc(&d_cell, sz_n * sizeof(int16_t));
    cudaMalloc(&d_th1, sz_r * sizeof(float));
    cudaMalloc(&d_th2, sz_r * sizeof(float));
    cudaMalloc(&d_L, sz_r * sizeof(float));
    cudaMalloc(&d_temp, sz_r * sizeof(float));
    cudaMalloc(&d_lambda, sz_r * sizeof(float));
    cudaMalloc(&d_step_p, sz_r * sizeof(float));
    cudaMalloc(&d_step_a, sz_r * sizeof(float));
    cudaMalloc(&d_step_l, sz_r * sizeof(float));
    cudaMalloc(&d_E_ov, sz_r * sizeof(float));
    cudaMalloc(&d_E_wall, sz_r * sizeof(float));
    cudaMalloc(&d_max_ov, sz_r * sizeof(float));
    cudaMalloc(&d_max_drift, sz_r * sizeof(float));
    cudaMalloc(&d_best_L, sz_r * sizeof(float));
    cudaMalloc(&d_best_ov, sz_r * sizeof(float));
    cudaMalloc(&d_best_score, sz_r * sizeof(float));
    cudaMalloc(&d_rng, sz_r * sizeof(uint64_t));
    cudaMalloc(&d_stats_tried, 6 * sizeof(unsigned long long));
    cudaMalloc(&d_stats_acc, 6 * sizeof(unsigned long long));

    cudaMemcpy(d_xycs, h_xycs.data(), sz_n * sizeof(float4), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), sz_n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_th1, h_th1.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_th2, h_th2.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_L, h_L.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_temp, h_temp.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lambda, h_lambda.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_step_p, h_step_p.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_step_a, h_step_a.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_step_l, h_step_l.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rng, h_rng.data(), sz_r * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_best_score, h_best_score.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_max_drift, 0, sz_r * sizeof(float));
    cudaMemset(d_stats_tried, 0, 6 * sizeof(unsigned long long));
    cudaMemset(d_stats_acc, 0, 6 * sizeof(unsigned long long));

    const int threads_per_block = 32; // spreads 1024 reps across 32/36 SMs on RTX 5060 Ti!
    const int blocks = (total_reps + threads_per_block - 1) / threads_per_block;

    init_grid_kernel<<<blocks, threads_per_block>>>(
        total_reps, n, inv_cell, gdim, d_xycs, d_head, d_next, d_prev, d_cell,
        d_sq_e, d_L, d_E_ov, d_E_wall, d_max_ov, side
    );
    cudaDeviceSynchronize();

    const int moves_per_chunk = 5000;
    const float T_end = 2.0e-5f;
    uint64_t total_moves = 0;
    int chunks = 0;
    int cur_cycle = 0;

    auto t0 = std::chrono::steady_clock::now();
    while (true) {
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (chunks > 0 && elapsed >= seconds) break;
        float progress = (float)std::min(1.0, elapsed / std::max(0.1, seconds));
        int cyc = std::min(cycles - 1, (int)(progress * cycles));
        float cyc_frac = progress * cycles - (float)cyc;
        if (cyc > cur_cycle) {
            cur_cycle = cyc;
            for (int r = 0; r < total_reps; ++r) h_tpeak[r] *= 0.65f;
        }
        float lam = 0.18f + 0.47f * progress;
        for (int r = 0; r < total_reps; ++r) {
            float tp = fmaxf(h_tpeak[r], T_end * 2.0f);
            h_temp[r] = tp * powf(T_end / tp, cyc_frac);
            h_lambda[r] = lam;
        }
        cudaMemcpy(d_temp, h_temp.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_lambda, h_lambda.data(), sz_r * sizeof(float), cudaMemcpyHostToDevice);

        l2_cyclic_sa_kernel<<<blocks, threads_per_block>>>(
            total_reps, n, moves_per_chunk, side, inv_cell, gdim, L_min_bound, L_cap,
            d_xycs, d_a, d_sq_e, d_head, d_next, d_prev, d_cell,
            d_th1, d_th2, d_L, d_temp, d_lambda, d_step_p, d_step_a, d_step_l,
            d_rng, d_E_ov, d_E_wall, d_max_ov, d_max_drift,
            d_best_xycs, d_best_a, d_best_L, d_best_ov, d_best_score,
            d_stats_tried, d_stats_acc, 0
        );
        cudaError_t kerr = cudaGetLastError();
        if (kerr != cudaSuccess) { fprintf(stderr, "CUDA kernel error: %s\n", cudaGetErrorString(kerr)); return 1; }
        cudaDeviceSynchronize();
        total_moves += (uint64_t)total_reps * moves_per_chunk;
        chunks++;
    }

    // Final Zero-T Fine Quench (15,000 moves/thread)
    l2_cyclic_sa_kernel<<<blocks, threads_per_block>>>(
        total_reps, n, 15000, side, inv_cell, gdim, L_min_bound, L_cap,
        d_xycs, d_a, d_sq_e, d_head, d_next, d_prev, d_cell,
        d_th1, d_th2, d_L, d_temp, d_lambda, d_step_p, d_step_a, d_step_l,
        d_rng, d_E_ov, d_E_wall, d_max_ov, d_max_drift,
        d_best_xycs, d_best_a, d_best_L, d_best_ov, d_best_score,
        d_stats_tried, d_stats_acc, 1
    );
    cudaDeviceSynchronize();
    total_moves += (uint64_t)total_reps * 15000ULL;

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<float4> h_best_xycs(sz_n);
    std::vector<float> h_best_a(sz_n), h_E_ov(sz_r), h_max_ov(sz_r), h_drift(sz_r), h_best_ov(sz_r);
    cudaMemcpy(h_xycs.data(), d_xycs, sz_n * sizeof(float4), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_a.data(), d_a, sz_n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_best_xycs.data(), d_best_xycs, sz_n * sizeof(float4), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_best_a.data(), d_best_a, sz_n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_best_score.data(), d_best_score, sz_r * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_best_ov.data(), d_best_ov, sz_r * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_E_ov.data(), d_E_ov, sz_r * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_max_ov.data(), d_max_ov, sz_r * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_drift.data(), d_max_drift, sz_r * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_L.data(), d_L, sz_r * sizeof(float), cudaMemcpyDeviceToHost);
    unsigned long long h_st[6], h_sa[6];
    cudaMemcpy(h_st, d_stats_tried, 6 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sa, d_stats_acc, 6 * sizeof(unsigned long long), cudaMemcpyDeviceToHost);

    float max_drift = 0.0f;
    for (int r = 0; r < total_reps; ++r) if (h_drift[r] > max_drift) max_drift = h_drift[r];

    std::vector<ExportCand> pool_cur, pool_nc;
    double global_min_ov = 1e30, nc_min_ov = 1e30, global_best_L = 1e30, nc_best_L = 1e30;
    std::string best_tag, nc_best_tag;

    for (int s = 0; s < num_seeds; ++s) {
        // Pick best final replica and best snapshot for this seed
        int best_fin = s * reps_per_seed;
        float best_fin_sc = h_L[best_fin] + 4.0f * h_max_ov[best_fin];
        int best_snap = -1;
        float best_snap_sc = 1e30f;
        for (int rl = 0; rl < reps_per_seed; ++rl) {
            int r = s * reps_per_seed + rl;
            float sc = h_L[r] + 4.0f * h_max_ov[r];
            if (sc < best_fin_sc) { best_fin_sc = sc; best_fin = r; }
            if (h_best_score[r] < best_snap_sc) { best_snap_sc = h_best_score[r]; best_snap = r; }
        }
        auto push_cand = [&](int r, bool use_snap) {
            ExportCand c;
            c.n = n;
            c.is_cur = rep_is_cur[r];
            const float4 *src_xy = use_snap ? (&h_best_xycs[(size_t)r * n]) : (&h_xycs[(size_t)r * n]);
            const float *src_a = use_snap ? (&h_best_a[(size_t)r * n]) : (&h_a[(size_t)r * n]);
            c.x.resize(n); c.y.resize(n); c.a.resize(n);
            for (int i = 0; i < n; ++i) { c.x[i] = src_xy[i].x; c.y[i] = src_xy[i].y; c.a[i] = src_a[i]; }
            eval_host_f64(n, src_xy, src_a, c.L_est, c.max_ov);
            c.energy = h_E_ov[r];
            c.source = (use_snap ? std::string("sn_") : std::string("")) + meta[s].tag;
            if (c.is_cur) pool_cur.push_back(std::move(c));
            else pool_nc.push_back(std::move(c));
        };
        push_cand(best_fin, false);
        if (best_snap >= 0) push_cand(best_snap, true);
    }

    auto rank_cmp = [](const ExportCand &a, const ExportCand &b) {
        bool fa = (a.max_ov < 0.015);
        bool fb = (b.max_ov < 0.015);
        if (fa != fb) return fa > fb;
        return (a.L_est + 4.0 * a.max_ov) < (b.L_est + 4.0 * b.max_ov);
    };
    std::sort(pool_cur.begin(), pool_cur.end(), rank_cmp);
    std::sort(pool_nc.begin(), pool_nc.end(), rank_cmp);

    for (const auto &c : pool_nc) {
        if (c.max_ov < nc_min_ov) { nc_min_ov = c.max_ov; nc_best_L = c.L_est; nc_best_tag = c.source; }
        if (c.max_ov < global_min_ov) { global_min_ov = c.max_ov; global_best_L = c.L_est; best_tag = c.source; }
    }
    for (const auto &c : pool_cur) {
        if (c.max_ov < global_min_ov) { global_min_ov = c.max_ov; global_best_L = c.L_est; best_tag = c.source; }
    }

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
    printf("gpu_l2_cyclic_sa GPU=%s n=%d seeds=%d reps=%d total=%d blk=%d chunks=%d dt=%.2fs rate=%.2fMmv/s L_cap=%.5f drift=%.2e min_ov=%.6f@%.5f (%s) nc_ov=%.6f@%.5f (%s) emit=%d\n",
           prop.name, n, num_seeds, reps_per_seed, total_reps, blocks, chunks, dt, mmvs, L_cap, max_drift,
           global_min_ov, global_best_L, best_tag.c_str(), nc_min_ov, nc_best_L, nc_best_tag.c_str(), (int)emitted.size());
    const char *mnames[6] = {"stress", "unif", "flip", "pair", "tele", "box"};
    printf("  move_acc:");
    for (int k = 0; k < 6; ++k) {
        double r = h_st[k] > 0 ? 100.0 * (double)h_sa[k] / (double)h_st[k] : 0.0;
        printf(" %s=%.1f%%", mnames[k], r);
    }
    printf("\n");

    cudaFree(d_xycs); cudaFree(d_best_xycs); cudaFree(d_a); cudaFree(d_best_a); cudaFree(d_sq_e);
    cudaFree(d_head); cudaFree(d_next); cudaFree(d_prev); cudaFree(d_cell);
    cudaFree(d_th1); cudaFree(d_th2); cudaFree(d_L); cudaFree(d_temp); cudaFree(d_lambda);
    cudaFree(d_step_p); cudaFree(d_step_a); cudaFree(d_step_l);
    cudaFree(d_E_ov); cudaFree(d_E_wall); cudaFree(d_max_ov); cudaFree(d_max_drift);
    cudaFree(d_best_L); cudaFree(d_best_ov); cudaFree(d_best_score);
    cudaFree(d_rng); cudaFree(d_stats_tried); cudaFree(d_stats_acc);
    return 0;
}
