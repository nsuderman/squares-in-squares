// Blackwell sm_120 (RTX 5060 Ti) Block-Parallel Exact-SAT Lubachevsky-Stillinger /
// Gensane-Ryckelynck Thermal Inflation Crystallizer.
//
// Exploits the hard-square liquid -> tetratic -> crystal phase transition at s in [0.82, 0.995]
// by inflating N independent crystals simultaneously (1 CUDA block of 128 threads per crystal)
// with zero spatial-grid bugs, exact 4-axis SAT overlap, adaptive step sizes, large-angle flips,
// and NPT box-breathing compression at s = 1.0002.
//
// SAFETY RULE: ALWAYS pins to GPU 0 and ABORTS if device 0 is not an RTX 5060!
//
// seeds.bin format:
//   int32 num_replicas, int32 n, int32 num_stages, int32 sweeps_per_stage
//   float s_init, float beta_start, float beta_mid, float beta_end, float p_start, float p_end, uint32 base_seed
//   For each replica b in [0, num_replicas):
//     float L_init, float L_floor, float s_start_override
//     float x[n], y[n], theta[n]
//
// out.bin format:
//   For each replica b in [0, num_replicas):
//     float best_L, float best_max_ov, float final_L, float final_max_ov
//     float best_x[n], best_y[n], best_theta[n]

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <chrono>

#define MAX_N 1024
#define BLOCK_SIZE 128
#define NUM_WARPS (BLOCK_SIZE / 32)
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
    return x;
}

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
    return 2.0f * rand_u01(s) - 1.0f;
}

__device__ __forceinline__ float wrap_pi4(float a) {
    float k = floorf((a + QRTR_PI_F) * INV_HALF_PI_F);
    return a - k * HALF_PI_F;
}

__device__ __forceinline__ float sat_ov_f(
    float xi, float yi, float ci, float si,
    float xj, float yj, float cj, float sj,
    float side
) {
    float dx = xj - xi;
    float dy = yj - yi;
    float max_d2 = 2.0f * side * side + 1e-6f;
    if (dx * dx + dy * dy >= max_d2) return 0.0f;

    float h = 0.5f * side;
    float sdt = sj * ci - cj * si;
    float cdt = cj * ci + sj * si;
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

__device__ __forceinline__ float wall_ov_f(float x, float y, float c, float s, float side, float L) {
    float r = 0.5f * side * (fabsf(c) + fabsf(s));
    float v = 0.0f;
    float d;
    d = r - x;     if (d > 0.0f) v += d;
    d = x + r - L; if (d > 0.0f) v += d;
    d = r - y;     if (d > 0.0f) v += d;
    d = y + r - L; if (d > 0.0f) v += d;
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float val, float *smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        for (int w = 0; w < NUM_WARPS; w++) s += smem[w];
        smem[0] = s;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max(float val, float *smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xFFFFFFFFu, val, off));
    }
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < NUM_WARPS; w++) m = fmaxf(m, smem[w]);
        smem[0] = m;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float compute_total_energy_block(
    const float *sx, const float *sy, const float *sc, const float *ss,
    int n, float side, float L, float ratio, float *red_smem
) {
    int tid = threadIdx.x;
    float e = 0.0f;
    float inv_r = ratio;
    for (int i = tid; i < n; i += BLOCK_SIZE) {
        float xi = sx[i] * inv_r;
        float yi = sy[i] * inv_r;
        float ci = sc[i];
        float si = ss[i];
        e += W_WALL * wall_ov_f(xi, yi, ci, si, side, L);
        for (int j = i + 1; j < n; j++) {
            float xj = sx[j] * inv_r;
            float yj = sy[j] * inv_r;
            e += sat_ov_f(xi, yi, ci, si, xj, yj, sc[j], ss[j], side);
        }
    }
    return block_reduce_sum(e, red_smem);
}

__device__ __forceinline__ float compute_max_ov_block(
    const float *sx, const float *sy, const float *sc, const float *ss,
    int n, float side, float L, float *red_smem
) {
    int tid = threadIdx.x;
    float m = 0.0f;
    for (int i = tid; i < n; i += BLOCK_SIZE) {
        float xi = sx[i];
        float yi = sy[i];
        float ci = sc[i];
        float si = ss[i];
        float w = wall_ov_f(xi, yi, ci, si, side, L);
        m = fmaxf(m, w);
        for (int j = i + 1; j < n; j++) {
            float ov = sat_ov_f(xi, yi, ci, si, sx[j], sy[j], sc[j], ss[j], side);
            m = fmaxf(m, ov);
        }
    }
    return block_reduce_max(m, red_smem);
}

struct SeedHeader {
    int32_t num_replicas;
    int32_t n;
    int32_t num_stages;
    int32_t sweeps_per_stage;
    float s_init;
    float beta_start;
    float beta_mid;
    float beta_end;
    float p_start;
    float p_end;
    uint32_t base_seed;
};

__global__ void ls_inflate_kernel(
    SeedHeader hdr,
    const float *in_L_init,
    const float *in_L_floor,
    const float *in_s_ovr,
    const float *in_x,
    const float *in_y,
    const float *in_th,
    float *out_best_L,
    float *out_best_ov,
    float *out_final_L,
    float *out_final_ov,
    float *out_bx,
    float *out_by,
    float *out_bth
) {
    int bid = blockIdx.x;
    if (bid >= hdr.num_replicas) return;
    int tid = threadIdx.x;
    int n = hdr.n;
    size_t base = (size_t)bid * (size_t)n;

    __shared__ float sx[MAX_N];
    __shared__ float sy[MAX_N];
    __shared__ float sth[MAX_N];
    __shared__ float sc[MAX_N];
    __shared__ float ss[MAX_N];
    __shared__ uint8_t in_c[MAX_N];
    __shared__ float red_smem[NUM_WARPS];

    // Shared control scalars written by thread 0
    __shared__ int s_idx, s_b;
    __shared__ float s_nx, s_ny, s_nth, s_nc, s_ns;
    __shared__ float s_ox, s_oy, s_oc, s_os;
    __shared__ float s_L, s_L_try, s_L_cap;
    __shared__ float s_E_old;
    __shared__ float s_cx, s_cy, s_R2, s_cdx, s_cdy;
    __shared__ int s_do_box, s_accept_box, s_coll_kind, s_coll_acc;

    for (int i = tid; i < n; i += BLOCK_SIZE) {
        float x = in_x[base + i];
        float y = in_y[base + i];
        float t = wrap_pi4(in_th[base + i]);
        sx[i] = x;
        sy[i] = y;
        sth[i] = t;
        float si, ci;
        __sincosf(t, &si, &ci);
        sc[i] = ci;
        ss[i] = si;
    }

    uint32_t rng = wang_hash(hdr.base_seed ^ (uint32_t)(bid * 747796405u + 2891336453u));
    float L_floor = in_L_floor[bid];
    float s0 = (in_s_ovr[bid] > 0.0f) ? in_s_ovr[bid] : hdr.s_init;
    if (tid == 0) {
        float l0 = fmaxf(L_floor, in_L_init[bid]);
        s_L = l0;
        s_L_cap = l0;
    }
    __syncthreads();

    const float s_target = 1.0002f;
    int inflate_stages = (hdr.num_stages * 4) / 5;
    if (inflate_stages < 2) inflate_stages = 2;
    int npt_stages = hdr.num_stages - inflate_stages;
    if (npt_stages < 1) npt_stages = 1;

    float step_xy = 0.12f;
    float step_th = 0.25f;
    float step_L = 0.008f;
    int acc_cnt = 0;
    int prop_cnt = 0;
    int box_acc = 0;
    int box_prop = 0;

    float best_L = 1e9f;
    float best_ov = 1e9f;

    // Initialize best snapshot buffer with starting state
    for (int i = tid; i < n; i += BLOCK_SIZE) {
        out_bx[base + i] = sx[i];
        out_by[base + i] = sy[i];
        out_bth[base + i] = sth[i];
    }

    for (int st = 0; st < hdr.num_stages; st++) {
        float s_cur, beta, pressure;
        int is_npt = (st >= inflate_stages);
        if (!is_npt) {
            float u = (float)st / (float)(inflate_stages - 1);
            float q = 1.0f - (1.0f - u) * (1.0f - u); // quadratic slow-down near s=1.0
            s_cur = s0 + (s_target - s0) * q;
            beta = hdr.beta_start * powf(hdr.beta_mid / hdr.beta_start, u);
            pressure = hdr.p_start;
        } else {
            float u = (npt_stages > 1) ? ((float)(st - inflate_stages) / (float)(npt_stages - 1)) : 1.0f;
            s_cur = s_target;
            beta = hdr.beta_mid * powf(hdr.beta_end / hdr.beta_mid, u);
            pressure = hdr.p_start + (hdr.p_end - hdr.p_start) * u;
        }

        int allow_box = is_npt;

        for (int sw = 0; sw < hdr.sweeps_per_stage; sw++) {
            // Collective defect move once per sweep when s_cur >= 0.75 (50% cluster-slide, 50% 2-square swap)
            if (s_cur >= 0.75f && n >= 4) {
                if (tid == 0) {
                    int kind = (rand_u01(rng) < 0.5f) ? 1 : 2;
                    int a = (int)(xorshift32(rng) % (uint32_t)n);
                    s_idx = a;
                    s_coll_kind = kind;
                    if (kind == 1) {
                        float R = 1.8f + 2.0f * rand_u01(rng);
                        s_cx = sx[a];
                        s_cy = sy[a];
                        s_R2 = R * R;
                        s_cdx = rand_sym(rng) * (0.5f * step_xy);
                        s_cdy = rand_sym(rng) * (0.5f * step_xy);
                    } else {
                        // Find a nearby square b within distance 2.8
                        float ax = sx[a], ay = sy[a];
                        int b_pick = -1;
                        int start = (int)(xorshift32(rng) % (uint32_t)n);
                        for (int k = 0; k < n; k++) {
                            int j = (start + k) % n;
                            if (j == a) continue;
                            float dx = sx[j] - ax, dy = sy[j] - ay;
                            if (dx * dx + dy * dy <= 7.84f) { b_pick = j; break; }
                        }
                        s_b = b_pick;
                    }
                }
                __syncthreads();

                if (s_coll_kind == 1) {
                    float cx = s_cx, cy = s_cy, R2 = s_R2, cdx = s_cdx, cdy = s_cdy, Lc = s_L;
                    for (int i = tid; i < n; i += BLOCK_SIZE) {
                        float dx = sx[i] - cx, dy = sy[i] - cy;
                        in_c[i] = (dx * dx + dy * dy <= R2) ? 1u : 0u;
                    }
                    __syncthreads();
                    float dE_loc = 0.0f;
                    for (int i = tid; i < n; i += BLOCK_SIZE) {
                        if (!in_c[i]) continue;
                        float oxi = sx[i], oyi = sy[i], ci = sc[i], si = ss[i];
                        float nxi = oxi + cdx, nyi = oyi + cdy;
                        dE_loc += W_WALL * (wall_ov_f(nxi, nyi, ci, si, s_cur, Lc) - wall_ov_f(oxi, oyi, ci, si, s_cur, Lc));
                        for (int j = 0; j < n; j++) {
                            if (in_c[j]) continue;
                            float xj = sx[j], yj = sy[j], cj = sc[j], sj = ss[j];
                            dE_loc += sat_ov_f(nxi, nyi, ci, si, xj, yj, cj, sj, s_cur)
                                    - sat_ov_f(oxi, oyi, ci, si, xj, yj, cj, sj, s_cur);
                        }
                    }
                    float dE = block_reduce_sum(dE_loc, red_smem);
                    if (tid == 0) {
                        int acc = (dE <= 0.0f);
                        if (!acc) {
                            float arg = -beta * dE;
                            if (arg > -20.0f && rand_u01(rng) < expf(arg)) acc = 1;
                        }
                        s_coll_acc = acc;
                    }
                    __syncthreads();
                    if (s_coll_acc) {
                        for (int i = tid; i < n; i += BLOCK_SIZE) {
                            if (in_c[i]) { sx[i] += cdx; sy[i] += cdy; }
                        }
                        __syncthreads();
                    }
                } else if (s_b >= 0) {
                    int a = s_idx, b = s_b;
                    float ax = sx[a], ay = sy[a], ca = sc[a], sa = ss[a];
                    float bx = sx[b], by = sy[b], cb = sc[b], sb = ss[b];
                    float dE_loc = 0.0f;
                    for (int j = tid; j < n; j += BLOCK_SIZE) {
                        if (j == a || j == b) continue;
                        float xj = sx[j], yj = sy[j], cj = sc[j], sj = ss[j];
                        float eo = sat_ov_f(ax, ay, ca, sa, xj, yj, cj, sj, s_cur)
                                 + sat_ov_f(bx, by, cb, sb, xj, yj, cj, sj, s_cur);
                        float en = sat_ov_f(bx, by, ca, sa, xj, yj, cj, sj, s_cur)
                                 + sat_ov_f(ax, ay, cb, sb, xj, yj, cj, sj, s_cur);
                        dE_loc += (en - eo);
                    }
                    float dE_pair = block_reduce_sum(dE_loc, red_smem);
                    if (tid == 0) {
                        float Lc = s_L;
                        float wo = wall_ov_f(ax, ay, ca, sa, s_cur, Lc) + wall_ov_f(bx, by, cb, sb, s_cur, Lc);
                        float wn = wall_ov_f(bx, by, ca, sa, s_cur, Lc) + wall_ov_f(ax, ay, cb, sb, s_cur, Lc);
                        float dE = dE_pair + W_WALL * (wn - wo);
                        int acc = (dE <= 0.0f);
                        if (!acc) {
                            float arg = -beta * dE;
                            if (arg > -20.0f && rand_u01(rng) < expf(arg)) acc = 1;
                        }
                        if (acc) {
                            sx[a] = bx; sy[a] = by;
                            sx[b] = ax; sy[b] = ay;
                        }
                    }
                    __syncthreads();
                }
            }

            for (int m = 0; m < n; m++) {
                if (tid == 0) {
                    int i = (int)(xorshift32(rng) % (uint32_t)n);
                    s_idx = i;
                    float ox = sx[i];
                    float oy = sy[i];
                    float ot = sth[i];
                    s_ox = ox; s_oy = oy; s_oc = sc[i]; s_os = ss[i];

                    float mv = rand_u01(rng);
                    float nx, ny, nt;
                    if (mv < 0.75f) {
                        nx = ox + rand_sym(rng) * step_xy;
                        ny = oy + rand_sym(rng) * step_xy;
                        nt = wrap_pi4(ot + rand_sym(rng) * step_th);
                    } else if (mv < 0.90f) {
                        // Large rotation flip enables upright <-> 23° <-> 45° domain changes
                        nx = ox + rand_sym(rng) * (0.25f * step_xy);
                        ny = oy + rand_sym(rng) * (0.25f * step_xy);
                        nt = wrap_pi4(ot + rand_sym(rng) * QRTR_PI_F);
                    } else if (s_cur < 0.92f) {
                        // Fluid-phase medium translation jump
                        nx = ox + rand_sym(rng) * 1.2f;
                        ny = oy + rand_sym(rng) * 1.2f;
                        nt = wrap_pi4(ot + rand_sym(rng) * QRTR_PI_F);
                    } else {
                        // Fine-scale polish move
                        nx = ox + rand_sym(rng) * (0.25f * step_xy);
                        ny = oy + rand_sym(rng) * (0.25f * step_xy);
                        nt = wrap_pi4(ot + rand_sym(rng) * (0.25f * step_th));
                    }
                    // Keep center gently inside box bounds to avoid runaway drift
                    float L_cur = s_L;
                    if (nx < 0.0f) nx = 0.0f; else if (nx > L_cur) nx = L_cur;
                    if (ny < 0.0f) ny = 0.0f; else if (ny > L_cur) ny = L_cur;
                    s_nx = nx; s_ny = ny; s_nth = nt;
                    float nsi, nci;
                    __sincosf(nt, &nsi, &nci);
                    s_nc = nci; s_ns = nsi;
                }
                __syncthreads();

                int i = s_idx;
                float ox = s_ox, oy = s_oy, oc = s_oc, os = s_os;
                float nx = s_nx, ny = s_ny, nc = s_nc, ns = s_ns;

                float dE_local = 0.0f;
                for (int j = tid; j < n; j += BLOCK_SIZE) {
                    if (j == i) continue;
                    float xj = sx[j], yj = sy[j], cj = sc[j], sj = ss[j];
                    float ov_o = sat_ov_f(ox, oy, oc, os, xj, yj, cj, sj, s_cur);
                    float ov_n = sat_ov_f(nx, ny, nc, ns, xj, yj, cj, sj, s_cur);
                    dE_local += (ov_n - ov_o);
                }
                float dE_pair = block_reduce_sum(dE_local, red_smem);

                if (tid == 0) {
                    float L_cur = s_L;
                    float w_o = wall_ov_f(ox, oy, oc, os, s_cur, L_cur);
                    float w_n = wall_ov_f(nx, ny, nc, ns, s_cur, L_cur);
                    float dE = dE_pair + W_WALL * (w_n - w_o);
                    prop_cnt++;
                    int acc = (dE <= 0.0f);
                    if (!acc) {
                        float arg = -beta * dE;
                        if (arg > -20.0f && rand_u01(rng) < expf(arg)) acc = 1;
                    }
                    if (acc) {
                        sx[i] = nx; sy[i] = ny; sth[i] = s_nth; sc[i] = nc; ss[i] = ns;
                        acc_cnt++;
                    }
                }
                __syncthreads();
            }

            // Adaptive step control + NPT box breathing every 2 sweeps
            if ((sw & 1) == 1) {
                if (tid == 0) {
                    float ar = (prop_cnt > 0) ? ((float)acc_cnt / (float)prop_cnt) : 0.35f;
                    if (ar > 0.40f) {
                        step_xy = fminf(0.50f, step_xy * 1.12f);
                        step_th = fminf(0.60f, step_th * 1.12f);
                    } else if (ar < 0.30f) {
                        step_xy = fmaxf(1e-4f, step_xy * 0.88f);
                        step_th = fmaxf(1e-4f, step_th * 0.88f);
                    }
                    acc_cnt = 0; prop_cnt = 0;
                    s_do_box = allow_box;
                    if (allow_box) {
                        float L_cur = s_L;
                        float dL = rand_sym(rng) * step_L;
                        float Ln = fminf(s_L_cap, fmaxf(L_floor, L_cur + dL));
                        s_L_try = Ln;
                    }
                }
                __syncthreads();

                if (s_do_box) {
                    float L_cur = s_L;
                    float L_try = s_L_try;
                    float ratio = (L_cur > 1e-6f) ? (L_try / L_cur) : 1.0f;
                    float E_old = compute_total_energy_block(sx, sy, sc, ss, n, s_cur, L_cur, 1.0f, red_smem);
                    float E_new = compute_total_energy_block(sx, sy, sc, ss, n, s_cur, L_try, ratio, red_smem);
                    if (tid == 0) {
                        float dH = (E_new - E_old) + pressure * (L_try - L_cur);
                        box_prop++;
                        int acc = (dH <= 0.0f);
                        if (!acc) {
                            float arg = -beta * dH;
                            if (arg > -20.0f && rand_u01(rng) < expf(arg)) acc = 1;
                        }
                        s_accept_box = acc;
                        if (acc) {
                            s_L = L_try;
                            box_acc++;
                        }
                        if (box_prop >= 8) {
                            float bar = (float)box_acc / (float)box_prop;
                            if (bar > 0.40f) step_L = fminf(0.03f, step_L * 1.18f);
                            else if (bar < 0.20f) step_L = fmaxf(1e-5f, step_L * 0.80f);
                            box_acc = 0; box_prop = 0;
                        }
                        s_E_old = ratio;
                    }
                    __syncthreads();
                    if (s_accept_box) {
                        float r = s_E_old;
                        for (int i = tid; i < n; i += BLOCK_SIZE) {
                            sx[i] *= r;
                            sy[i] *= r;
                        }
                        __syncthreads();
                    }
                }
            }
        }

        // Snapshot tracking during NPT phase at s >= 1.0
        if (is_npt) {
            float L_cur = s_L;
            float mov = compute_max_ov_block(sx, sy, sc, ss, n, 1.0f, L_cur, red_smem);
            int take = 0;
            if (mov < 0.008f && (best_ov >= 0.008f || L_cur < best_L)) take = 1;
            else if (best_ov >= 0.008f && mov < best_ov) take = 1;
            if (take) {
                best_L = L_cur;
                best_ov = mov;
                for (int i = tid; i < n; i += BLOCK_SIZE) {
                    out_bx[base + i] = sx[i];
                    out_by[base + i] = sy[i];
                    out_bth[base + i] = sth[i];
                }
            }
        }
    }

    float L_fin = s_L;
    float mov_fin = compute_max_ov_block(sx, sy, sc, ss, n, 1.0f, L_fin, red_smem);
    if (best_L > 1e8f) {
        best_L = L_fin;
        best_ov = mov_fin;
        for (int i = tid; i < n; i += BLOCK_SIZE) {
            out_bx[base + i] = sx[i];
            out_by[base + i] = sy[i];
            out_bth[base + i] = sth[i];
        }
    }
    if (tid == 0) {
        out_best_L[bid] = best_L;
        out_best_ov[bid] = best_ov;
        out_final_L[bid] = L_fin;
        out_final_ov[bid] = mov_fin;
    }
}

static void check_cuda(cudaError_t e, const char *msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA ERROR (%s): %s\n", msg, cudaGetErrorString(e));
        exit(1);
    }
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <seeds.bin> <out.bin>\n", argv[0]);
        return 1;
    }

    check_cuda(cudaSetDevice(0), "setDevice(0)");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    if (strstr(prop.name, "5060") == nullptr) {
        fprintf(stderr, "ABORT: GPU 0 is '%s', expected RTX 5060!\n", prop.name);
        return 1;
    }
    fprintf(stderr, "GPU 0 verified: %s (sm_%d%d, %d SMs)\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    FILE *fin = fopen(argv[1], "rb");
    if (!fin) { perror("fopen seeds.bin"); return 1; }
    SeedHeader hdr{};
    if (fread(&hdr, sizeof(hdr), 1, fin) != 1) {
        fprintf(stderr, "bad header\n"); return 1;
    }
    if (hdr.n <= 0 || hdr.n > MAX_N || hdr.num_replicas <= 0) {
        fprintf(stderr, "invalid dims n=%d reps=%d\n", hdr.n, hdr.num_replicas);
        return 1;
    }
    size_t R = (size_t)hdr.num_replicas;
    size_t N = (size_t)hdr.n;
    size_t RN = R * N;

    std::vector<float> h_Li(R), h_Lf(R), h_sovr(R);
    std::vector<float> h_x(RN), h_y(RN), h_th(RN);
    for (size_t b = 0; b < R; b++) {
        if (fread(&h_Li[b], 4, 1, fin) != 1 ||
            fread(&h_Lf[b], 4, 1, fin) != 1 ||
            fread(&h_sovr[b], 4, 1, fin) != 1 ||
            fread(&h_x[b * N], 4, N, fin) != N ||
            fread(&h_y[b * N], 4, N, fin) != N ||
            fread(&h_th[b * N], 4, N, fin) != N) {
            fprintf(stderr, "truncated seeds.bin at replica %zu\n", b);
            return 1;
        }
    }
    fclose(fin);

    float *d_Li, *d_Lf, *d_sovr, *d_x, *d_y, *d_th;
    float *d_bL, *d_bov, *d_fL, *d_fov, *d_bx, *d_by, *d_bth;
    check_cuda(cudaMalloc(&d_Li, R * 4), "m Li");
    check_cuda(cudaMalloc(&d_Lf, R * 4), "m Lf");
    check_cuda(cudaMalloc(&d_sovr, R * 4), "m sovr");
    check_cuda(cudaMalloc(&d_x, RN * 4), "m x");
    check_cuda(cudaMalloc(&d_y, RN * 4), "m y");
    check_cuda(cudaMalloc(&d_th, RN * 4), "m th");
    check_cuda(cudaMalloc(&d_bL, R * 4), "m bL");
    check_cuda(cudaMalloc(&d_bov, R * 4), "m bov");
    check_cuda(cudaMalloc(&d_fL, R * 4), "m fL");
    check_cuda(cudaMalloc(&d_fov, R * 4), "m fov");
    check_cuda(cudaMalloc(&d_bx, RN * 4), "m bx");
    check_cuda(cudaMalloc(&d_by, RN * 4), "m by");
    check_cuda(cudaMalloc(&d_bth, RN * 4), "m bth");

    check_cuda(cudaMemcpy(d_Li, h_Li.data(), R * 4, cudaMemcpyHostToDevice), "cp Li");
    check_cuda(cudaMemcpy(d_Lf, h_Lf.data(), R * 4, cudaMemcpyHostToDevice), "cp Lf");
    check_cuda(cudaMemcpy(d_sovr, h_sovr.data(), R * 4, cudaMemcpyHostToDevice), "cp sovr");
    check_cuda(cudaMemcpy(d_x, h_x.data(), RN * 4, cudaMemcpyHostToDevice), "cp x");
    check_cuda(cudaMemcpy(d_y, h_y.data(), RN * 4, cudaMemcpyHostToDevice), "cp y");
    check_cuda(cudaMemcpy(d_th, h_th.data(), RN * 4, cudaMemcpyHostToDevice), "cp th");

    auto t0 = std::chrono::steady_clock::now();
    ls_inflate_kernel<<<(int)R, BLOCK_SIZE>>>(
        hdr, d_Li, d_Lf, d_sovr, d_x, d_y, d_th,
        d_bL, d_bov, d_fL, d_fov, d_bx, d_by, d_bth
    );
    check_cuda(cudaGetLastError(), "kernel launch");
    check_cuda(cudaDeviceSynchronize(), "kernel sync");
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> h_bL(R), h_bov(R), h_fL(R), h_fov(R);
    std::vector<float> h_bx(RN), h_by(RN), h_bth(RN);
    check_cuda(cudaMemcpy(h_bL.data(), d_bL, R * 4, cudaMemcpyDeviceToHost), "cp bL");
    check_cuda(cudaMemcpy(h_bov.data(), d_bov, R * 4, cudaMemcpyDeviceToHost), "cp bov");
    check_cuda(cudaMemcpy(h_fL.data(), d_fL, R * 4, cudaMemcpyDeviceToHost), "cp fL");
    check_cuda(cudaMemcpy(h_fov.data(), d_fov, R * 4, cudaMemcpyDeviceToHost), "cp fov");
    check_cuda(cudaMemcpy(h_bx.data(), d_bx, RN * 4, cudaMemcpyDeviceToHost), "cp bx");
    check_cuda(cudaMemcpy(h_by.data(), d_by, RN * 4, cudaMemcpyDeviceToHost), "cp by");
    check_cuda(cudaMemcpy(h_bth.data(), d_bth, RN * 4, cudaMemcpyDeviceToHost), "cp bth");

    FILE *fout = fopen(argv[2], "wb");
    if (!fout) { perror("fopen out.bin"); return 1; }
    for (size_t b = 0; b < R; b++) {
        fwrite(&h_bL[b], 4, 1, fout);
        fwrite(&h_bov[b], 4, 1, fout);
        fwrite(&h_fL[b], 4, 1, fout);
        fwrite(&h_fov[b], 4, 1, fout);
        fwrite(&h_bx[b * N], 4, N, fout);
        fwrite(&h_by[b * N], 4, N, fout);
        fwrite(&h_bth[b * N], 4, N, fout);
    }
    fclose(fout);

    double total_moves = (double)R * (double)hdr.num_stages * (double)hdr.sweeps_per_stage * (double)N;
    fprintf(stderr, "ls_inflate done: reps=%zu n=%zu stages=%d sweeps=%d dt=%.2fs (%.2f Mmv/s)\n",
            R, N, hdr.num_stages, hdr.sweeps_per_stage, dt, total_moves / (dt * 1e6));
    return 0;
}
