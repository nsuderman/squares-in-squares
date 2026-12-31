// Blackwell sm_120 (RTX 5060 Ti) Curved-Angle-Field Cavity Crystallizer Engine.
// MAX_M = 640: holds [0..n_free) free cavity squares, [n_free..n_free+n_bnd) tethered/unpinned
// upright staircase teeth, and [n_free+n_bnd..M) static 2nd-ring upright guard in shared memory.
// Safety rule: ALWAYS pins to GPU 0 and aborts if device 0 is not an RTX 5060.
//
// Input CAVF binary (--in):
//   Header (16B): uint32 magic=0x43415646, uint32 n_total, uint32 num_cavities, float l_pub
//   Per cavity:   uint32 n_free, n_bnd, n_guard, n_deep; float l_tgt; uint32 tag_id;
//                 followed by n_total * 3 float32 (x, y, angle) in [0, l_tgt]^2
//
// Output MODF binary (--out, consumed by Rust `rect-forge-promote --skip-rect`):
//   Header (20B): uint32 magic=0x4D4F4446, uint32 m (=n_total), uint32 count, double h_fixed (=l_pub)
//   Followed by `count` records of `n_total * 3` float64 (x, y, angle).

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

#define MAX_M 640
#define BLOCK_SIZE 128
#define MAX_OWN 5
#define BATCH_BLOCKS 512
#define PI_F 3.14159265358979323846f
#define CAVF_MAGIC 0x43415646u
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

__device__ void compute_cavity_forces(
    int m_tot,
    int n_free,
    int n_act, // n_free + n_bnd
    float b_rigid,
    float tau,
    float l_cur,
    float wall_w,
    float k_pos,
    float k_ang,
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ st,
    const float* __restrict__ sc,
    const float* __restrict__ ss,
    const float* __restrict__ x0,
    const float* __restrict__ y0,
    const float* __restrict__ t0,
    float fx_o[MAX_OWN],
    float fy_o[MAX_OWN],
    float ft_o[MAX_OWN],
    float own_ov[MAX_OWN],
    float &local_max_ov
) {
    const float w_disk = 1.0f - b_rigid;
    const float w_sat = b_rigid;
    const float d_disk = 0.98f + 0.02f * b_rigid;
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
        if (i >= n_act) {
            fx_o[own] = 0.0f;
            fy_o[own] = 0.0f;
            ft_o[own] = 0.0f;
            own_ov[own] = 0.0f;
            continue;
        }

        float xi = sx[i], yi = sy[i], ci = sc[i], si = ss[i];
        float fxi = 0.0f, fyi = 0.0f, fti = 0.0f;
        float i_ov = 0.0f;

        if (i >= n_free) {
            fxi += k_pos * (x0[i] - xi);
            fyi += k_pos * (y0[i] - yi);
            fti += k_ang * wrap_pi4(t0[i] - st[i]);
        }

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
        if (exact_wv > i_ov) i_ov = exact_wv;

        for (int j = 0; j < m_tot; ++j) {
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
                if (ex_ov > i_ov) i_ov = ex_ov;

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
        own_ov[own] = i_ov;
        if (i_ov > local_max_ov) local_max_ov = i_ov;
    }
}

__global__ void cavity_forge_kernel(
    int num_cavities,
    const int* __restrict__ cav_n_free,
    const int* __restrict__ cav_n_bnd,
    const int* __restrict__ cav_m_tot,
    const float* __restrict__ cav_l_tgt,
    const int* __restrict__ cav_off,     // offset in floats into cav_xyz
    const float* __restrict__ cav_xyz,   // packed M * 3 per cavity
    int round_idx,
    uint32_t base_seed,
    float* __restrict__ out_xyz,         // [BATCH_BLOCKS * MAX_M * 3]
    float* __restrict__ out_ov,
    int* __restrict__ out_cid,
    int* __restrict__ out_bad
) {
    __shared__ float sx[MAX_M];
    __shared__ float sy[MAX_M];
    __shared__ float st[MAX_M];
    __shared__ float sc[MAX_M];
    __shared__ float ss[MAX_M];
    __shared__ float x0[MAX_M];
    __shared__ float y0[MAX_M];
    __shared__ float t0[MAX_M];
    __shared__ float red[BLOCK_SIZE >> 5];

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t rng = wang_hash(base_seed ^ (uint32_t)(bid * 1664525u + tid * 1013904223u + 19u));

    const int cid = (bid + round_idx * 131) % num_cavities;
    const int n_free = cav_n_free[cid];
    const int n_bnd = cav_n_bnd[cid];
    const int n_act = n_free + n_bnd;
    const int m_tot = cav_m_tot[cid];
    const float l_tgt = cav_l_tgt[cid];
    const float* cptr = cav_xyz + (size_t)cav_off[cid];

    // Replica stratification: 50% gentle sheared-curved continuation, 25% medium melt, 25% deep fluid
    const int scls = bid & 3;
    const float b_start = (scls == 0) ? 0.75f : ((scls == 1) ? 0.90f : ((scls == 2) ? 0.45f : 0.15f));
    const float pos_amp = (scls == 0) ? 0.045f : ((scls == 1) ? 0.015f : ((scls == 2) ? 0.10f : 0.22f));
    const float ang_amp = (scls == 0) ? 0.06f : ((scls == 1) ? 0.02f : ((scls == 2) ? 0.12f : 0.30f));
    const bool do_kick = (scls == 1);

    for (int own = 0; own < MAX_OWN; ++own) {
        int i = tid + own * BLOCK_SIZE;
        if (i >= m_tot) break;
        float bx = cptr[3 * i + 0];
        float by = cptr[3 * i + 1];
        float bt = cptr[3 * i + 2];
        x0[i] = bx;
        y0[i] = by;
        t0[i] = bt;

        float px = bx, py = by, pt = bt;
        // NEVER jitter u_bnd or u_guard (i >= n_free)!
        if (i < n_free) {
            px = fminf(fmaxf(bx + rng_sym(rng) * pos_amp, 0.5f), fmaxf(l_tgt - 0.5f, 0.5f));
            py = fminf(fmaxf(by + rng_sym(rng) * pos_amp, 0.5f), fmaxf(l_tgt - 0.5f, 0.5f));
            pt = wrap_pi4(bt + rng_sym(rng) * ang_amp);
        }
        sx[i] = px;
        sy[i] = py;
        st[i] = pt;
        __sincosf(pt, &ss[i], &sc[i]);
    }
    __syncthreads();

    const float st_frac[5] = {0.00f, 0.35f, 0.70f, 0.95f, 1.00f};
    const float st_pad[5]  = {0.020f, 0.010f, 0.004f, 0.001f, 0.000f};
    const float st_tau[5]  = {0.020f, 0.010f, 0.004f, 0.0012f, 0.00025f};
    const int   st_it[5]   = {600,    700,    800,    1200,    1800};
    const float st_kpos[5] = {18.0f,  12.0f,  5.0f,   0.6f,    0.15f};
    const float st_kang[5] = {35.0f,  25.0f,  12.0f,  3.0f,    1.2f};
    const float wall_w = 4.0f;

    float vx[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vy[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float vt[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float fx[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float fy[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float ft[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float own_ov[MAX_OWN] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float local_ov = 0.0f;
    float final_ov = 1.0f;

    for (int stg = 0; stg < 5; ++stg) {
        float b = b_start + (1.0f - b_start) * st_frac[stg];
        float l_cur = l_tgt + st_pad[stg];
        float tau = st_tau[stg];
        int iters = st_it[stg];
        float k_pos = st_kpos[stg];
        float k_ang = st_kang[stg];

        // Optional localized kick at start of Stage 3 on jammed free squares
        if (stg == 3 && do_kick) {
            for (int own = 0; own < MAX_OWN; ++own) {
                int i = tid + own * BLOCK_SIZE;
                if (i < n_free && own_ov[own] > 0.012f) {
                    float nx = fminf(fmaxf(sx[i] + rng_sym(rng) * 0.06f, 0.5f), fmaxf(l_cur - 0.5f, 0.5f));
                    float ny = fminf(fmaxf(sy[i] + rng_sym(rng) * 0.06f, 0.5f), fmaxf(l_cur - 0.5f, 0.5f));
                    float nt = wrap_pi4(st[i] + rng_sym(rng) * 0.08f);
                    sx[i] = nx; sy[i] = ny; st[i] = nt;
                    __sincosf(nt, &ss[i], &sc[i]);
                }
            }
            __syncthreads();
        }

        float dt = 0.012f;
        float alpha = 0.12f;
        int n_pos = 0;
        for (int own = 0; own < MAX_OWN; ++own) {
            vx[own] = 0.0f; vy[own] = 0.0f; vt[own] = 0.0f;
        }

        compute_cavity_forces(
            m_tot, n_free, n_act, b, tau, l_cur, wall_w, k_pos, k_ang,
            sx, sy, st, sc, ss, x0, y0, t0, fx, fy, ft, own_ov, local_ov
        );

        for (int it = 0; it < iters; ++it) {
            float p_loc = 0.0f, v2_loc = 0.0f, f2_loc = 0.0f;
            for (int own = 0; own < MAX_OWN; ++own) {
                int i = tid + own * BLOCK_SIZE;
                if (i >= n_act) break;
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
                    if (i >= n_act) break;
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
                if (i >= n_act) break;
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

            compute_cavity_forces(
                m_tot, n_free, n_act, b, tau, l_cur, wall_w, k_pos, k_ang,
                sx, sy, st, sc, ss, x0, y0, t0, fx, fy, ft, own_ov, local_ov
            );

            for (int own = 0; own < MAX_OWN; ++own) {
                int i = tid + own * BLOCK_SIZE;
                if (i >= n_act) break;
                vx[own] += half_dt * fx[own];
                vy[own] += half_dt * fy[own];
                vt[own] += half_dt * ft[own] * 1.6f;
            }
        }

        if (stg == 4) {
            final_ov = block_reduce_max(local_ov, red);
        }
    }

    int bad_loc = 0;
    size_t base = (size_t)bid * MAX_M * 3;
    for (int own = 0; own < MAX_OWN; ++own) {
        int i = tid + own * BLOCK_SIZE;
        if (i >= m_tot) break;
        float px = sx[i], py = sy[i], pt = st[i];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pt)) {
            bad_loc = 1; px = 0.0f; py = 0.0f; pt = 0.0f;
        }
        out_xyz[base + 3 * i + 0] = px;
        out_xyz[base + 3 * i + 1] = py;
        out_xyz[base + 3 * i + 2] = pt;
    }
    if (tid == 0) {
        out_ov[bid] = final_ov;
        out_cid[bid] = cid;
        out_bad[bid] = bad_loc;
    }
}

struct CavityHost {
    int n_free, n_bnd, n_guard, n_deep, m_tot;
    float l_tgt;
    uint32_t tag_id;
    std::vector<float> active_xyz; // m_tot * 3
    std::vector<float> deep_xyz;   // n_deep * 3
};

struct CandMeta {
    int cid;
    float ov;
    std::vector<float> active_xyz; // m_tot * 3
};

int main(int argc, char** argv) {
    const char* in_path = nullptr;
    const char* out_path = nullptr;
    int rounds = 6, keep = 64;
    uint64_t seed = 1701;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--keep") == 0 && i + 1 < argc) keep = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
    }
    if (!in_path || !out_path) {
        fprintf(stderr, "Usage: %s --in <cavf.bin> --rounds <R> --keep <K> --seed <S> --out <modf.bin>\n", argv[0]);
        return 1;
    }

    // MANDATORY GPU 0 RTX 5060 Ti safety guard
    cudaSetDevice(0);
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess || strstr(prop.name, "5060") == nullptr) {
        fprintf(stderr, "ABORT: GPU 0 is '%s', expected RTX 5060!\n", err == cudaSuccess ? prop.name : cudaGetErrorString(err));
        return 2;
    }

    FILE* sf = fopen(in_path, "rb");
    if (!sf) { fprintf(stderr, "Failed to open %s\n", in_path); return 3; }
    uint32_t magic = 0, n_total = 0, num_cavs = 0;
    float l_pub = 0.0f;
    if (fread(&magic, 4, 1, sf) != 1 || fread(&n_total, 4, 1, sf) != 1 ||
        fread(&num_cavs, 4, 1, sf) != 1 || fread(&l_pub, 4, 1, sf) != 1) {
        fprintf(stderr, "Bad CAVF header\n"); fclose(sf); return 3;
    }
    if (magic != CAVF_MAGIC || num_cavs == 0 || n_total == 0) {
        fprintf(stderr, "CAVF mismatch: magic=0x%08x n=%u cavs=%u\n", magic, n_total, num_cavs);
        fclose(sf); return 3;
    }

    std::vector<CavityHost> cavs(num_cavs);
    std::vector<int> h_nfree(num_cavs), h_nbnd(num_cavs), h_mtot(num_cavs), h_off(num_cavs);
    std::vector<float> h_ltgt(num_cavs), h_cav_xyz;
    int max_m = 0;

    for (uint32_t c = 0; c < num_cavs; ++c) {
        uint32_t hdr[4], tag_id;
        float lt;
        if (fread(hdr, 4, 4, sf) != 4 || fread(&lt, 4, 1, sf) != 1 || fread(&tag_id, 4, 1, sf) != 1) {
            fprintf(stderr, "Truncated CAVF cavity header\n"); fclose(sf); return 3;
        }
        int nf = (int)hdr[0], nb = (int)hdr[1], ng = (int)hdr[2], nd = (int)hdr[3];
        int mt = nf + nb + ng;
        if (mt > MAX_M || nf + nb + ng + nd != (int)n_total) {
            fprintf(stderr, "Invalid CAVF sizes: nf=%d nb=%d ng=%d nd=%d n_total=%u\n", nf, nb, ng, nd, n_total);
            fclose(sf); return 3;
        }
        std::vector<float> buf((size_t)n_total * 3);
        if (fread(buf.data(), sizeof(float), buf.size(), sf) != buf.size()) {
            fprintf(stderr, "Truncated CAVF payload\n"); fclose(sf); return 3;
        }
        cavs[c].n_free = nf;
        cavs[c].n_bnd = nb;
        cavs[c].n_guard = ng;
        cavs[c].n_deep = nd;
        cavs[c].m_tot = mt;
        cavs[c].l_tgt = lt;
        cavs[c].tag_id = tag_id;
        cavs[c].active_xyz.assign(buf.begin(), buf.begin() + (size_t)mt * 3);
        cavs[c].deep_xyz.assign(buf.begin() + (size_t)mt * 3, buf.end());

        h_nfree[c] = nf;
        h_nbnd[c] = nb;
        h_mtot[c] = mt;
        h_ltgt[c] = lt;
        h_off[c] = (int)h_cav_xyz.size();
        h_cav_xyz.insert(h_cav_xyz.end(), cavs[c].active_xyz.begin(), cavs[c].active_xyz.end());
        if (mt > max_m) max_m = mt;
    }
    fclose(sf);

    int *d_nfree, *d_nbnd, *d_mtot, *d_off, *d_cid, *d_bad;
    float *d_ltgt, *d_cav_xyz, *d_out_xyz, *d_out_ov;
    cudaMalloc(&d_nfree, num_cavs * sizeof(int));
    cudaMalloc(&d_nbnd, num_cavs * sizeof(int));
    cudaMalloc(&d_mtot, num_cavs * sizeof(int));
    cudaMalloc(&d_off, num_cavs * sizeof(int));
    cudaMalloc(&d_ltgt, num_cavs * sizeof(float));
    cudaMalloc(&d_cav_xyz, h_cav_xyz.size() * sizeof(float));
    cudaMalloc(&d_out_xyz, (size_t)BATCH_BLOCKS * MAX_M * 3 * sizeof(float));
    cudaMalloc(&d_out_ov, BATCH_BLOCKS * sizeof(float));
    cudaMalloc(&d_cid, BATCH_BLOCKS * sizeof(int));
    cudaMalloc(&d_bad, BATCH_BLOCKS * sizeof(int));

    cudaMemcpy(d_nfree, h_nfree.data(), num_cavs * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_nbnd, h_nbnd.data(), num_cavs * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mtot, h_mtot.data(), num_cavs * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_off, h_off.data(), num_cavs * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ltgt, h_ltgt.data(), num_cavs * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cav_xyz, h_cav_xyz.data(), h_cav_xyz.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float> h_out_xyz((size_t)BATCH_BLOCKS * MAX_M * 3), h_out_ov(BATCH_BLOCKS);
    std::vector<int> h_cid(BATCH_BLOCKS), h_bad(BATCH_BLOCKS);
    std::vector<CandMeta> pool;
    pool.reserve((size_t)rounds * BATCH_BLOCKS / 4 + keep);

    int feas_cnt = 0, near_cnt = 0, bad_cnt = 0;
    float global_min_ov = 1e9f;
    uint32_t best_tag = 0;
    const int per_cav_cap = std::max(4, keep / std::max(1, (int)(num_cavs / 2)));

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < rounds; ++r) {
        uint32_t rseed = (uint32_t)((seed ^ (uint64_t)r * 0x9E3779B97F4A7C15ULL) & 0xFFFFFFFFu);
        cavity_forge_kernel<<<BATCH_BLOCKS, BLOCK_SIZE>>>(
            (int)num_cavs, d_nfree, d_nbnd, d_mtot, d_ltgt, d_off, d_cav_xyz,
            r, rseed, d_out_xyz, d_out_ov, d_cid, d_bad
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA launch error: %s\n", cudaGetErrorString(err));
            return 4;
        }
        cudaMemcpy(h_out_xyz.data(), d_out_xyz, h_out_xyz.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_out_ov.data(), d_out_ov, h_out_ov.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_cid.data(), d_cid, h_cid.size() * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bad.data(), d_bad, h_bad.size() * sizeof(int), cudaMemcpyDeviceToHost);

        for (int b = 0; b < BATCH_BLOCKS; ++b) {
            float ov = h_out_ov[b];
            if (h_bad[b] || !std::isfinite(ov)) { ++bad_cnt; continue; }
            int cid = h_cid[b];
            if (ov < global_min_ov) {
                global_min_ov = ov;
                best_tag = cavs[cid].tag_id;
            }
            if (ov < 1e-4f) ++feas_cnt;
            if (ov < 0.015f) ++near_cnt;

            if ((int)pool.size() < keep * 4 || ov < pool.back().ov) {
                CandMeta cm;
                cm.cid = cid;
                cm.ov = ov;
                size_t base = (size_t)b * MAX_M * 3;
                int mt = cavs[cid].m_tot;
                cm.active_xyz.assign(h_out_xyz.begin() + base, h_out_xyz.begin() + base + (size_t)mt * 3);
                pool.push_back(std::move(cm));
            }
        }
        std::sort(pool.begin(), pool.end(), [](const CandMeta& a, const CandMeta& b) { return a.ov < b.ov; });
        if ((int)pool.size() > keep * 8) pool.resize(keep * 8);
    }

    // Select diverse top `keep` with per-cavity cap, then backfill if short
    std::vector<int> cav_used(num_cavs, 0);
    std::vector<int> sel;
    sel.reserve(keep);
    for (int i = 0; i < (int)pool.size() && (int)sel.size() < keep; ++i) {
        int c = pool[i].cid;
        if (cav_used[c] < per_cav_cap) {
            sel.push_back(i);
            cav_used[c]++;
        }
    }
    for (int i = 0; i < (int)pool.size() && (int)sel.size() < keep; ++i) {
        if (std::find(sel.begin(), sel.end(), i) == sel.end()) {
            sel.push_back(i);
        }
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int total_reps = rounds * BATCH_BLOCKS;
    printf("[gpu-cav] n=%u cavs=%u max_M=%d rounds=%d reps=%d (%.1f reps/s) | feas(<1e-4)=%d near(<0.015)=%d min_ov=%.6f (tag=%u) bad=%d | %.2fs\n",
           n_total, num_cavs, max_m, rounds, total_reps, total_reps / fmax(elapsed, 1e-6),
           feas_cnt, near_cnt, global_min_ov, best_tag, bad_cnt, elapsed);
    fflush(stdout);

    FILE* fp = fopen(out_path, "wb");
    if (!fp) { fprintf(stderr, "Failed to open %s\n", out_path); return 5; }
    uint32_t mmagic = MODF_MAGIC;
    uint32_t cnt = (uint32_t)sel.size();
    double h_fixed = (double)l_pub;
    fwrite(&mmagic, 4, 1, fp);
    fwrite(&n_total, 4, 1, fp);
    fwrite(&cnt, 4, 1, fp);
    fwrite(&h_fixed, 8, 1, fp);

    std::vector<double> rec((size_t)n_total * 3);
    for (int idx : sel) {
        const CandMeta& cm = pool[idx];
        const CavityHost& ch = cavs[cm.cid];
        for (int i = 0; i < ch.m_tot * 3; ++i) rec[i] = (double)cm.active_xyz[i];
        int off = ch.m_tot * 3;
        for (int i = 0; i < ch.n_deep * 3; ++i) rec[off + i] = (double)ch.deep_xyz[i];
        fwrite(rec.data(), sizeof(double), rec.size(), fp);
    }
    fclose(fp);

    cudaFree(d_nfree); cudaFree(d_nbnd); cudaFree(d_mtot); cudaFree(d_off);
    cudaFree(d_ltgt); cudaFree(d_cav_xyz); cudaFree(d_out_xyz); cudaFree(d_out_ov);
    cudaFree(d_cid); cudaFree(d_bad);
    return 0;
}
