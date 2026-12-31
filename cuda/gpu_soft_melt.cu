// Blackwell sm_120 (RTX 5060 Ti) Multi-Depth Partial-Melt Soft-to-Rigid Continuation Engine.
// MAX_M = 512 (covers all gap puzzles up to n=512 directly in shared memory!).
// Safety rule: ALWAYS pins to GPU 0 and aborts if device 0 is not an RTX 5060.
//
// Input seed binary (optional, --init-bin):
//   uint32 magic = 0x534D4C54 ("SMLT"), uint32 n, uint32 num_seeds
//   Followed by `num_seeds` records of `n * 3` float32 (x, y, angle) in [0, L]^2.
//
// Output binary (MODF format, consumed by Rust `rect-forge-promote --skip-rect`):
//   uint32 magic = 0x4D4F4446 ("MODF"), uint32 m (=n), uint32 count, double h_fixed (=l_tgt)
//   Followed by `count` records of `n * 3` float64 (x, y, angle).

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

#define MAX_M 512
#define BLOCK_SIZE 128
#define MAX_OWN 4
#define BATCH_BLOCKS 512
#define PI_F 3.14159265358979323846f
#define SMLT_MAGIC 0x534D4C54u
#define MODF_MAGIC 0x4D4F4446u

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
    const float hp = 0.5f * PI_F;
    const float qp = 0.25f * PI_F;
    float r = fmodf(a + qp, hp);
    if (r < 0.0f) r += hp;
    return r - qp;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* red) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    unsigned mask = 0xFFFFFFFFu;
    val = isfinite(val) ? val : 0.0f;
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

__device__ __forceinline__ float block_reduce_max(float val, float* red) {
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

__device__ void compute_forces(
    int n,
    float b_rigid,
    float tau,
    float l_cur,
    float wall_w,
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ sc,
    const float* __restrict__ ss,
    float fx_o[MAX_OWN],
    float fy_o[MAX_OWN],
    float ft_o[MAX_OWN],
    float &local_max_ov
) {
    const float w_disk = 1.0f - b_rigid;
    const float w_sat = b_rigid;
    const float d_disk = 1.0f + 0.12f * w_disk;
    const float d_disk2 = d_disk * d_disk;
    const float h = 0.5f;
    const float eps = 1e-4f;
    const float eps2 = eps * eps;
    const float inv_tau = 1.0f / fmaxf(tau, 1e-5f);
    const float max_d = fmaxf(d_disk, 1.425f + 4.0f * tau);
    const float max_d2 = max_d * max_d;

    local_max_ov = 0.0f;
    int tid = threadIdx.x;

    for (int own = 0; own < MAX_OWN; ++own) {
        int i = tid + own * BLOCK_SIZE;
        if (i >= n) break;

        float xi = sx[i], yi = sy[i], ci = sc[i], si = ss[i];
        float fxi = 0.0f, fyi = 0.0f, fti = 0.0f;

        float ac = sqrtf(ci * ci + eps2);
        float as = sqrtf(si * si + eps2);
        float r_sat = 0.5f * (ac + as);
        float r_wall = 0.5f * w_disk + w_sat * r_sat;
        float dr_dth = 0.5f * w_sat * (si * ci * (1.0f / as - 1.0f / ac));

        float wv0 = r_wall - xi;
        if (wv0 > 0.0f) { fxi += wall_w * wv0; fti -= wall_w * wv0 * dr_dth; }
        float wv1 = xi + r_wall - l_cur;
        if (wv1 > 0.0f) { fxi -= wall_w * wv1; fti -= wall_w * wv1 * dr_dth; }
        float wv2 = r_wall - yi;
        if (wv2 > 0.0f) { fyi += wall_w * wv2; fti -= wall_w * wv2 * dr_dth; }
        float wv3 = yi + r_wall - l_cur;
        if (wv3 > 0.0f) { fyi -= wall_w * wv3; fti -= wall_w * wv3 * dr_dth; }

        float r_exact = 0.5f * (fabsf(ci) + fabsf(si));
        float exact_wv = fmaxf(fmaxf(r_exact - xi, xi + r_exact - l_cur),
                               fmaxf(r_exact - yi, yi + r_exact - l_cur));
        if (exact_wv > local_max_ov) local_max_ov = exact_wv;

        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float dx = sx[j] - xi;
            float dy = sy[j] - yi;
            float d2 = dx * dx + dy * dy;
            if (d2 >= max_d2) continue;

            if (w_disk > 0.0f && d2 < d_disk2) {
                float dist = sqrtf(d2 + 1e-10f);
                float ov_d = d_disk - dist;
                float coef = w_disk * ov_d / dist;
                fxi -= coef * dx;
                fyi -= coef * dy;
            }

            if (w_sat > 0.0f) {
                float cj = sc[j], sj = ss[j];
                float sdt = sj * ci - cj * si;
                float cdt = cj * ci + sj * si;

                float lim_ex = h * (1.0f + fabsf(cdt) + fabsf(sdt));
                float p0 =  dx * ci + dy * si;
                float p1 = -dx * si + dy * ci;
                float p2 =  dx * cj + dy * sj;
                float p3 = -dx * sj + dy * cj;
                float ex_ov = fminf(fminf(lim_ex - fabsf(p0), lim_ex - fabsf(p1)),
                                    fminf(lim_ex - fabsf(p2), lim_ex - fabsf(p3)));
                if (ex_ov > local_max_ov) local_max_ov = ex_ov;

                float acdt = sqrtf(cdt * cdt + eps2);
                float asdt = sqrtf(sdt * sdt + eps2);
                float lim = h * (1.0f + acdt + asdt);
                float d_acdt = cdt / acdt;
                float d_asdt = sdt / asdt;
                float dlim_dthi = h * (d_acdt * sdt - d_asdt * cdt);

                float a0 = sqrtf(p0 * p0 + eps2);
                float a1 = sqrtf(p1 * p1 + eps2);
                float a2 = sqrtf(p2 * p2 + eps2);
                float a3 = sqrtf(p3 * p3 + eps2);
                float o0 = lim - a0;
                float o1 = lim - a1;
                float o2 = lim - a2;
                float o3 = lim - a3;
                float mn = fminf(fminf(o0, o1), fminf(o2, o3));
                float e0 = __expf(-(o0 - mn) * inv_tau);
                float e1 = __expf(-(o1 - mn) * inv_tau);
                float e2 = __expf(-(o2 - mn) * inv_tau);
                float e3 = __expf(-(o3 - mn) * inv_tau);
                float se = e0 + e1 + e2 + e3;
                float smin = mn - tau * __logf(se);

                if (smin > 0.0f) {
                    float scale = w_sat * smin / se;
                    float w0 = scale * e0;
                    float w1 = scale * e1;
                    float w2 = scale * e2;
                    float w3 = scale * e3;

                    float q0 = p0 / a0;
                    float q1 = p1 / a1;
                    float q2 = p2 / a2;
                    float q3 = p3 / a3;

                    fxi -= w0 * q0 * ci - w1 * q1 * si + w2 * q2 * cj - w3 * q3 * sj;
                    fyi -= w0 * q0 * si + w1 * q1 * ci + w2 * q2 * sj + w3 * q3 * cj;
                    float dE_dthi = (w0 + w1 + w2 + w3) * dlim_dthi - w0 * q0 * p1 + w1 * q1 * p0;
                    fti -= dE_dthi;
                }
            }
        }

        fx_o[own] = fxi;
        fy_o[own] = fyi;
        ft_o[own] = fti;
    }
}

__global__ void soft_melt_kernel(
    int n,
    float l_tgt,
    int num_seeds,
    const float* __restrict__ seeds_xyz, // [num_seeds * n * 3]
    int round_idx,
    uint32_t base_seed,
    float* __restrict__ out_x,
    float* __restrict__ out_y,
    float* __restrict__ out_th,
    float* __restrict__ out_ov,
    int* __restrict__ out_bad
) {
    __shared__ float sx[MAX_M];
    __shared__ float sy[MAX_M];
    __shared__ float st[MAX_M];
    __shared__ float sc[MAX_M];
    __shared__ float ss[MAX_M];
    __shared__ float red[BLOCK_SIZE >> 5];

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t rng = wang_hash(base_seed ^ (uint32_t)(bid * 1664525u + tid * 1013904223u + 17u));
    uint32_t brng = wang_hash(base_seed ^ (uint32_t)(bid * 2246822519u + 3266489917u));

    const bool use_seed = (num_seeds > 0) && ((bid & 3) != 3);
    const float b_table[4]   = {0.25f, 0.45f, 0.65f, 0.80f};
    const float amp_table[4] = {0.06f, 0.14f, 0.25f, 0.40f};
    const float ang_table[4] = {0.08f, 0.18f, 0.35f, 0.55f};

    const int depth = (bid >> 2) & 3;
    const float b_start = use_seed ? b_table[depth] : 0.00f;
    const float pos_amp = amp_table[(bid >> 4) & 3];
    const float ang_amp = ang_table[(bid >> 4) & 3];
    const bool do_qslide = use_seed && ((bid & 7) == 1 || (bid & 7) == 5);
    const int q_sel = (int)(rng_step(brng) & 3u);
    const float qs_dx = (rng_uni(brng) < 0.5f ? -1.0f : 1.0f) * (0.20f + 0.25f * rng_uni(brng));
    const float qs_dy = (rng_uni(brng) < 0.5f ? -1.0f : 1.0f) * (0.20f + 0.25f * rng_uni(brng));
    const float half_l = 0.5f * l_tgt;

    const int sid = (num_seeds > 0) ? ((bid + round_idx * 131) % num_seeds) : 0;
    const float* sptr = seeds_xyz ? (seeds_xyz + (size_t)sid * n * 3) : nullptr;

    // De-novo params if !use_seed
    const int dfam = (bid >> 2) & 3;
    const float th0 = (15.0f + 29.0f * rng_uni(brng)) * (PI_F / 180.0f) * (rng_uni(brng) < 0.5f ? 1.0f : -1.0f);
    const float beta = (rng_uni(brng) * 2.0f - 1.0f) * 0.35f;
    const int k_side = max(1, (int)ceilf(sqrtf((float)n)));

    for (int own = 0; own < MAX_OWN; ++own) {
        int i = tid + own * BLOCK_SIZE;
        if (i >= n) break;
        float px, py, pt;
        if (use_seed && sptr) {
            px = sptr[3 * i + 0];
            py = sptr[3 * i + 1];
            pt = sptr[3 * i + 2];
            if (do_qslide) {
                int qi = (px >= half_l ? 1 : 0) + (py >= half_l ? 2 : 0);
                if (qi == q_sel) {
                    px += qs_dx;
                    py += qs_dy;
                }
            }
            px += rng_sym(rng) * pos_amp;
            py += rng_sym(rng) * pos_amp;
            pt += rng_sym(rng) * ang_amp;
        } else {
            int c = i % k_side;
            int r = i / k_side;
            float gx = 0.55f + (k_side > 1 ? ((float)c / (float)(k_side - 1)) * (l_tgt - 1.1f) : 0.0f);
            float gy = 0.55f + (k_side > 1 ? ((float)r / (float)(k_side - 1)) * (l_tgt - 1.1f) : 0.0f);
            if (dfam == 0) {
                px = 0.5f + rng_uni(rng) * fmaxf(l_tgt - 1.0f, 0.1f);
                py = 0.5f + rng_uni(rng) * fmaxf(l_tgt - 1.0f, 0.1f);
                pt = rng_sym(rng) * (0.25f * PI_F);
            } else if (dfam == 1) {
                // Diagonal band seed
                px = gx + rng_sym(rng) * 0.15f;
                py = gy + rng_sym(rng) * 0.15f;
                pt = (fabsf(gx - gy) < 3.5f) ? (th0 + rng_sym(rng) * 0.08f) : (rng_sym(rng) * 0.05f);
            } else if (dfam == 2) {
                // Sheared lanes
                px = gx + ((r & 1) ? 0.35f : 0.0f) + rng_sym(rng) * 0.15f;
                py = gy + rng_sym(rng) * 0.15f;
                pt = th0 + rng_sym(rng) * 0.08f;
            } else {
                // Curved fan
                px = gx + rng_sym(rng) * 0.15f;
                py = gy + rng_sym(rng) * 0.15f;
                pt = th0 + beta * (gy / fmaxf(l_tgt, 1.0f) - 0.5f) + rng_sym(rng) * 0.08f;
            }
        }
        px = fminf(fmaxf(px, 0.5f), fmaxf(l_tgt - 0.5f, 0.5f));
        py = fminf(fmaxf(py, 0.5f), fmaxf(l_tgt - 0.5f, 0.5f));
        pt = wrap_pi4(pt);
        sx[i] = px; sy[i] = py; st[i] = pt;
        __sincosf(pt, &ss[i], &sc[i]);
    }
    __syncthreads();

    const float st_frac[5] = {0.00f, 0.30f, 0.62f, 0.86f, 1.00f};
    const float st_pad[5]  = {0.035f, 0.020f, 0.008f, 0.002f, 0.000f};
    const float st_tau[5]  = {0.030f, 0.015f, 0.006f, 0.002f, 0.00035f};
    const int   st_it[5]   = {500,    600,    700,    800,    1400};
    const float wall_w = 4.0f;

    float vx[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f};
    float vy[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f};
    float vt[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fx[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f};
    float fy[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f};
    float ft[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f};
    float final_ov = 1.0f;

    for (int stg = 0; stg < 5; ++stg) {
        float b = b_start + (1.0f - b_start) * st_frac[stg];
        float l_cur = l_tgt + st_pad[stg];
        float tau = st_tau[stg];
        int iters = st_it[stg];

        float dt = 0.012f;
        float alpha = 0.12f;
        int n_pos = 0;
        for (int own = 0; own < MAX_OWN; ++own) {
            vx[own] = 0.0f; vy[own] = 0.0f; vt[own] = 0.0f;
        }

        float local_ov = 0.0f;
        compute_forces(n, b, tau, l_cur, wall_w, sx, sy, sc, ss, fx, fy, ft, local_ov);

        for (int it = 0; it < iters; ++it) {
            float p_loc = 0.0f, v2_loc = 0.0f, f2_loc = 0.0f;
            for (int own = 0; own < MAX_OWN; ++own) {
                int i = tid + own * BLOCK_SIZE;
                if (i >= n) break;
                p_loc += vx[own] * fx[own] + vy[own] * fy[own] + vt[own] * ft[own];
                v2_loc += vx[own] * vx[own] + vy[own] * vy[own] + vt[own] * vt[own];
                f2_loc += fx[own] * fx[own] + fy[own] * fy[own] + ft[own] * ft[own];
            }
            float P = block_reduce_sum(p_loc, red);
            float v2 = block_reduce_sum(v2_loc, red);
            float f2 = block_reduce_sum(f2_loc, red);

            if (P > 0.0f) {
                float scale = (f2 > 1e-18f) ? sqrtf(v2 / f2) : 0.0f;
                float om = 1.0f - alpha;
                for (int own = 0; own < MAX_OWN; ++own) {
                    int i = tid + own * BLOCK_SIZE;
                    if (i >= n) break;
                    vx[own] = om * vx[own] + alpha * scale * fx[own];
                    vy[own] = om * vy[own] + alpha * scale * fy[own];
                    vt[own] = om * vt[own] + alpha * scale * ft[own];
                }
                ++n_pos;
                if (n_pos > 5) {
                    dt = fminf(dt * 1.1f, 0.032f);
                    alpha *= 0.99f;
                }
            } else {
                for (int own = 0; own < MAX_OWN; ++own) {
                    vx[own] = 0.0f; vy[own] = 0.0f; vt[own] = 0.0f;
                }
                dt = fmaxf(dt * 0.5f, 1e-4f);
                alpha = 0.12f;
                n_pos = 0;
            }

            const float half_dt = 0.5f * dt;
            const float max_disp = 0.075f;
            for (int own = 0; own < MAX_OWN; ++own) {
                int i = tid + own * BLOCK_SIZE;
                if (i >= n) break;
                vx[own] += half_dt * fx[own];
                vy[own] += half_dt * fy[own];
                vt[own] += half_dt * ft[own] * 1.6f;

                float dx = dt * vx[own];
                float dy = dt * vy[own];
                float dth = dt * vt[own];
                float mag = sqrtf(dx * dx + dy * dy);
                if (mag > max_disp) {
                    float s = max_disp / mag;
                    dx *= s; dy *= s;
                }
                dth = fminf(fmaxf(dth, -0.09f), 0.09f);

                float nx = sx[i] + dx;
                float ny = sy[i] + dy;
                float nt = wrap_pi4(st[i] + dth);
                if (!isfinite(nx) || !isfinite(ny) || !isfinite(nt)) {
                    nx = sx[i]; ny = sy[i]; nt = st[i];
                    vx[own] = 0.0f; vy[own] = 0.0f; vt[own] = 0.0f;
                }
                sx[i] = nx; sy[i] = ny; st[i] = nt;
                __sincosf(nt, &ss[i], &sc[i]);
            }
            __syncthreads();

            compute_forces(n, b, tau, l_cur, wall_w, sx, sy, sc, ss, fx, fy, ft, local_ov);

            for (int own = 0; own < MAX_OWN; ++own) {
                int i = tid + own * BLOCK_SIZE;
                if (i >= n) break;
                vx[own] += half_dt * fx[own];
                vy[own] += half_dt * fy[own];
                vt[own] += half_dt * ft[own] * 1.6f;
            }

            if (stg == 4 && ((it + 1) % 200 == 0)) {
                float mx_ov = block_reduce_max(local_ov, red);
                if (mx_ov < 0.0012f) {
                    l_cur = fmaxf(l_tgt - 0.006f, l_cur - 0.0015f);
                } else if (mx_ov > 0.020f) {
                    l_cur = fminf(l_tgt + 0.018f, l_cur + 0.002f);
                }
                final_ov = mx_ov;
            }
        }
        if (stg == 4) {
            final_ov = block_reduce_max(local_ov, red);
        }
    }

    int bad_loc = 0;
    for (int own = 0; own < MAX_OWN; ++own) {
        int i = tid + own * BLOCK_SIZE;
        if (i >= n) break;
        float px = sx[i], py = sy[i], pt = st[i];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pt)) {
            bad_loc = 1; px = 0.0f; py = 0.0f; pt = 0.0f;
        }
        size_t off = (size_t)bid * n + i;
        out_x[off] = px;
        out_y[off] = py;
        out_th[off] = pt;
    }
    if (tid == 0) {
        out_ov[bid] = final_ov;
        out_bad[bid] = bad_loc;
    }
}

static double sat_ov_f64(double ax, double ay, double at, double bx, double by, double bt) {
    double dx = bx - ax, dy = by - ay;
    if (dx * dx + dy * dy >= 2.02) return -1.0;
    double sa = sin(at), ca = cos(at);
    double sb = sin(bt), cb = cos(bt);
    double dt = bt - at;
    double lim = 0.5 * (1.0 + fabs(cos(dt)) + fabs(sin(dt)));
    double o0 = lim - fabs(dx * ca + dy * sa);
    double o1 = lim - fabs(-dx * sa + dy * ca);
    double o2 = lim - fabs(dx * cb + dy * sb);
    double o3 = lim - fabs(-dx * sb + dy * cb);
    return fmin(fmin(o0, o1), fmin(o2, o3));
}

struct KeptSol {
    double rank;
    double l_meas;
    double max_ov;
    std::vector<double> data; // n * 3
};

int main(int argc, char** argv) {
    int n = 0, rounds = 6, keep = 64;
    double l_tgt = 0.0, l_cur = 0.0;
    uint64_t seed = 1501;
    const char* init_bin = nullptr;
    const char* out_path = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) n = atoi(argv[++i]);
        else if (strcmp(argv[i], "--l-tgt") == 0 && i + 1 < argc) l_tgt = atof(argv[++i]);
        else if (strcmp(argv[i], "--l-cur") == 0 && i + 1 < argc) l_cur = atof(argv[++i]);
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--keep") == 0 && i + 1 < argc) keep = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--init-bin") == 0 && i + 1 < argc) init_bin = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
    }
    if (n <= 0 || n > MAX_M || l_tgt <= 0.0 || !out_path) {
        fprintf(stderr, "Usage: %s --n <1..512> --l-tgt <L> --l-cur <L> --rounds <R> --keep <K> --seed <S> [--init-bin <smlt>] --out <modf>\n", argv[0]);
        return 1;
    }
    if (l_cur <= 0.0) l_cur = l_tgt;

    // MANDATORY GPU 0 RTX 5060 Ti safety guard
    cudaSetDevice(0);
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess || strstr(prop.name, "5060") == nullptr) {
        fprintf(stderr, "ABORT: GPU 0 is '%s', expected RTX 5060!\n", err == cudaSuccess ? prop.name : cudaGetErrorString(err));
        return 2;
    }

    int num_seeds = 0;
    float* d_seeds = nullptr;
    if (init_bin) {
        FILE* sf = fopen(init_bin, "rb");
        if (!sf) { fprintf(stderr, "Failed to open init-bin %s\n", init_bin); return 3; }
        uint32_t magic = 0, sn = 0, sc = 0;
        if (fread(&magic, 4, 1, sf) != 1 || fread(&sn, 4, 1, sf) != 1 || fread(&sc, 4, 1, sf) != 1) {
            fprintf(stderr, "Bad SMLT header\n"); fclose(sf); return 3;
        }
        if (magic != SMLT_MAGIC || (int)sn != n) {
            fprintf(stderr, "SMLT header mismatch: magic=0x%08x n=%u (expected %d)\n", magic, sn, n);
            fclose(sf); return 3;
        }
        num_seeds = (int)sc;
        std::vector<float> h_seeds((size_t)num_seeds * n * 3);
        if (fread(h_seeds.data(), sizeof(float), h_seeds.size(), sf) != h_seeds.size()) {
            fprintf(stderr, "Truncated SMLT payload\n"); fclose(sf); return 3;
        }
        fclose(sf);
        cudaMalloc(&d_seeds, h_seeds.size() * sizeof(float));
        cudaMemcpy(d_seeds, h_seeds.data(), h_seeds.size() * sizeof(float), cudaMemcpyHostToDevice);
    }

    const size_t total_sq = (size_t)BATCH_BLOCKS * n;
    float *d_x, *d_y, *d_th, *d_ov;
    int *d_bad;
    cudaMalloc(&d_x, total_sq * sizeof(float));
    cudaMalloc(&d_y, total_sq * sizeof(float));
    cudaMalloc(&d_th, total_sq * sizeof(float));
    cudaMalloc(&d_ov, BATCH_BLOCKS * sizeof(float));
    cudaMalloc(&d_bad, BATCH_BLOCKS * sizeof(int));

    std::vector<float> h_x(total_sq), h_y(total_sq), h_th(total_sq), h_ov(BATCH_BLOCKS);
    std::vector<int> h_bad(BATCH_BLOCKS);
    std::vector<KeptSol> kept;
    kept.reserve(keep + BATCH_BLOCKS);

    int feas_cnt = 0, near_cnt = 0, bad_cnt = 0;
    double global_min_ov = 1e9;
    double best_l = 1e9;

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < rounds; ++r) {
        uint32_t rseed = (uint32_t)((seed ^ (uint64_t)r * 0x9E3779B97F4A7C15ULL) & 0xFFFFFFFFu);
        soft_melt_kernel<<<BATCH_BLOCKS, BLOCK_SIZE>>>(
            n, (float)l_tgt, num_seeds, d_seeds, r, rseed, d_x, d_y, d_th, d_ov, d_bad
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA launch error: %s\n", cudaGetErrorString(err));
            return 4;
        }
        cudaMemcpy(h_x.data(), d_x, total_sq * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_y.data(), d_y, total_sq * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_th.data(), d_th, total_sq * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ov.data(), d_ov, BATCH_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bad.data(), d_bad, BATCH_BLOCKS * sizeof(int), cudaMemcpyDeviceToHost);

        for (int b = 0; b < BATCH_BLOCKS; ++b) {
            if (h_bad[b]) { ++bad_cnt; continue; }
            double minx = 1e9, maxx = -1e9, miny = 1e9, maxy = -1e9;
            size_t base = (size_t)b * n;
            for (int i = 0; i < n; ++i) {
                double x = h_x[base + i], y = h_y[base + i], t = h_th[base + i];
                double he = 0.5 * (fabs(cos(t)) + fabs(sin(t)));
                if (x - he < minx) minx = x - he;
                if (x + he > maxx) maxx = x + he;
                if (y - he < miny) miny = y - he;
                if (y + he > maxy) maxy = y + he;
            }
            double l_meas = fmax(maxx - minx, maxy - miny);
            double max_ov = 0.0;
            for (int i = 0; i < n; ++i) {
                double ax = h_x[base + i], ay = h_y[base + i], at = h_th[base + i];
                for (int j = i + 1; j < n; ++j) {
                    double ov = sat_ov_f64(ax, ay, at, h_x[base + j], h_y[base + j], h_th[base + j]);
                    if (ov > max_ov) max_ov = ov;
                }
            }
            if (!std::isfinite(max_ov) || !std::isfinite(l_meas)) { ++bad_cnt; continue; }
            if (max_ov < global_min_ov) global_min_ov = max_ov;
            if (max_ov < 1e-4) {
                ++feas_cnt;
                if (l_meas < best_l) best_l = l_meas;
            }
            if (max_ov < 0.015) ++near_cnt;

            double rank = (max_ov <= 0.015) ? (l_meas + 0.8 * max_ov) : (100.0 + max_ov);
            if ((int)kept.size() < keep || rank < kept.back().rank) {
                bool dup = false;
                for (const auto& k : kept) {
                    if (fabs(k.rank - rank) < 1e-6 && fabs(k.max_ov - max_ov) < 1e-6 &&
                        fabs(k.data[0] - ((double)h_x[base] - minx)) < 1e-3) {
                        dup = true; break;
                    }
                }
                if (!dup) {
                    KeptSol ks;
                    ks.rank = rank;
                    ks.l_meas = l_meas;
                    ks.max_ov = max_ov;
                    ks.data.resize((size_t)n * 3);
                    for (int i = 0; i < n; ++i) {
                        ks.data[3 * i + 0] = (double)h_x[base + i] - minx;
                        ks.data[3 * i + 1] = (double)h_y[base + i] - miny;
                        ks.data[3 * i + 2] = (double)h_th[base + i];
                    }
                    kept.push_back(std::move(ks));
                }
            }
        }
        std::sort(kept.begin(), kept.end(), [](const KeptSol& a, const KeptSol& b) { return a.rank < b.rank; });
        if ((int)kept.size() > keep) kept.resize(keep);
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int total_reps = rounds * BATCH_BLOCKS;
    printf("[gpu-melt] n=%3d L_tgt=%.5f cur=%.5f rounds=%d reps=%d (%.1f reps/s) | feas(<1e-4)=%d near(<0.015)=%d min_ov=%.6f best_L=%.6f bad=%d | %.2fs\n",
           n, l_tgt, l_cur, rounds, total_reps, total_reps / fmax(elapsed, 1e-6),
           feas_cnt, near_cnt, global_min_ov, best_l < 1e8 ? best_l : -1.0, bad_cnt, elapsed);
    fflush(stdout);

    FILE* fp = fopen(out_path, "wb");
    if (!fp) { fprintf(stderr, "Failed to open %s\n", out_path); return 5; }
    uint32_t magic = MODF_MAGIC;
    uint32_t nu = (uint32_t)n;
    uint32_t cnt = (uint32_t)kept.size();
    fwrite(&magic, 4, 1, fp);
    fwrite(&nu, 4, 1, fp);
    fwrite(&cnt, 4, 1, fp);
    fwrite(&l_tgt, 8, 1, fp);
    for (const auto& ks : kept) {
        fwrite(ks.data.data(), sizeof(double), (size_t)n * 3, fp);
    }
    fclose(fp);

    if (d_seeds) cudaFree(d_seeds);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_th); cudaFree(d_ov); cudaFree(d_bad);
    return 0;
}
