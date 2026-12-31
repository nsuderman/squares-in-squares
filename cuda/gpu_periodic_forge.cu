// Blackwell sm_120 (RTX 5060 Ti) Periodic Oblique-Strip Crystallizer Engine.
// Packs m unit squares inside a periodic channel with integer period (px, py)
// sandwiched between interlocking left & right upright staircases separated by W = w + f.
// Safety rule: ALWAYS pins to GPU 0 and aborts if device 0 is not an RTX 5060.
//
// Output PSTR binary (--out, consumed by Rust `periodic-compact`):
//   Header (28B): uint32 magic=0x50535452, int32 px, int32 py, uint32 w_int,
//                 uint32 m, uint32 dy_mode, uint32 count
//   Per cell:     double W, uint32 sr, float ov, followed by m * 3 double (x, y, angle)

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <chrono>

#define MAX_FREE 64
#define MAX_WALL 16
#define BLOCK_SIZE 64
#define BATCH_BLOCKS 512
#define PI_F 3.14159265358979323846f
#define PSTR_MAGIC 0x50535452u

__host__ __device__ __forceinline__ int floor_div_i(int a, int b) {
    int q = a / b;
    int r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) --q;
    return q;
}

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
    float sum = (tid < 2) ? red[tid] : 0.0f;
    if (warp == 0) {
        sum += __shfl_down_sync(mask, sum, 1);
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
    float mx = (tid < 2) ? red[tid] : 0.0f;
    if (warp == 0) {
        mx = fmaxf(mx, __shfl_down_sync(mask, mx, 1));
        if (lane == 0) red[0] = mx;
    }
    __syncthreads();
    float res = red[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void sat_pair_force(
    float xi, float yi, float ci, float si,
    float xj, float yj, float cj, float sj,
    float w_disk, float w_sat, float d_disk, float d_disk2,
    float tau, float inv_tau, float max_d2, float pair_w,
    float &fxi, float &fyi, float &fti, float &max_ov
) {
    float dx = xj - xi;
    float dy = yj - yi;
    float d2 = dx * dx + dy * dy;
    if (d2 >= max_d2) return;

    if (w_disk > 0.0f && d2 < d_disk2) {
        float dist = sqrtf(d2 + 1e-10f);
        float ov_d = d_disk - dist;
        float coef = pair_w * w_disk * ov_d / dist;
        fxi -= coef * dx;
        fyi -= coef * dy;
    }

    if (w_sat > 0.0f) {
        const float h = 0.5f;
        const float eps = 1e-4f;
        const float eps2 = eps * eps;
        float sdt = sj * ci - cj * si;
        float cdt = cj * ci + sj * si;

        float lim_ex = h * (1.0f + fabsf(cdt) + fabsf(sdt));
        float p0 =  dx * ci + dy * si;
        float p1 = -dx * si + dy * ci;
        float p2 =  dx * cj + dy * sj;
        float p3 = -dx * sj + dy * cj;
        float ex_ov = fminf(fminf(lim_ex - fabsf(p0), lim_ex - fabsf(p1)),
                            fminf(lim_ex - fabsf(p2), lim_ex - fabsf(p3)));
        if (ex_ov > max_ov) max_ov = ex_ov;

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
            float scale = pair_w * w_sat * smin / se;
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

__device__ void compute_periodic_forces(
    int m, int px, int py, int w_int, int dy_mode, int sr, float W,
    float b_rigid, float tau,
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ sc,
    const float* __restrict__ ss,
    float &fxi, float &fyi, float &fti, float &i_ov
) {
    int tid = threadIdx.x;
    fxi = 0.0f; fyi = 0.0f; fti = 0.0f; i_ov = 0.0f;
    if (tid >= m) return;

    const float w_disk = 1.0f - b_rigid;
    const float w_sat = b_rigid;
    const float d_disk = 0.96f + 0.04f * b_rigid;
    const float d_disk2 = d_disk * d_disk;
    const float inv_tau = 1.0f / fmaxf(tau, 1e-5f);
    const float max_d = fmaxf(d_disk, 1.425f + 4.0f * tau);
    const float max_d2 = max_d * max_d;
    const int k_max = (py == 1) ? 2 : 1;
    const float wall_w = 2.5f;
    const float fpx = (float)px;
    const float fpy = (float)py;
    const float dy_shift = dy_mode ? (W - (float)w_int) : 0.0f;

    float xi = sx[tid], yi = sy[tid], ci = sc[tid], si = ss[tid];

    // Free-free periodic pairs
    for (int k = -k_max; k <= k_max; ++k) {
        float ox = (float)k * fpx;
        float oy = (float)k * fpy;
        for (int j = 0; j < m; ++j) {
            if (j == tid && k == 0) continue;
            sat_pair_force(xi, yi, ci, si, sx[j] + ox, sy[j] + oy, sc[j], ss[j],
                           w_disk, w_sat, d_disk, d_disk2, tau, inv_tau, max_d2, 1.0f,
                           fxi, fyi, fti, i_ov);
        }
    }

    // Left and right upright staircase teeth (angle = 0 => cj=1, sj=0)
    for (int k = -k_max; k <= k_max; ++k) {
        float ox = (float)k * fpx;
        float oy = (float)k * fpy;
        for (int jr = 0; jr < py; ++jr) {
            float xl = (float)floor_div_i(jr * px, py) - 0.5f + ox;
            float yl = (float)jr + 0.5f + oy;
            sat_pair_force(xi, yi, ci, si, xl, yl, 1.0f, 0.0f,
                           w_disk, w_sat, d_disk, d_disk2, tau, inv_tau, max_d2, wall_w,
                           fxi, fyi, fti, i_ov);

            int xr_base = floor_div_i((jr + sr) * px, py);
            float xr = W + 0.5f + (float)xr_base + ox;
            float yr = (float)jr + 0.5f + dy_shift + oy;
            sat_pair_force(xi, yi, ci, si, xr, yr, 1.0f, 0.0f,
                           w_disk, w_sat, d_disk, d_disk2, tau, inv_tau, max_d2, wall_w,
                           fxi, fyi, fti, i_ov);
        }
    }

    // Containment guardrail preventing tunneling behind left/right staircases
    int row_i = (int)floorf(yi);
    if (row_i < 0) row_i = 0;
    if (row_i >= py) row_i = py - 1;
    float xl_face = (float)floor_div_i(row_i * px, py);
    float xr_face = W + (float)floor_div_i((row_i + sr) * px, py);
    if (xi < xl_face + 0.1f) {
        fxi += 10.0f * (xl_face + 0.1f - xi);
    } else if (xi > xr_face - 0.1f) {
        fxi -= 10.0f * (xi - (xr_face - 0.1f));
    }
}

__global__ void periodic_forge_kernel(
    int px, int py, int w_int, int m, int dy_mode, int sr, float w_init,
    int round_idx, uint32_t base_seed,
    float* __restrict__ out_xyz,
    float* __restrict__ out_W,
    int* __restrict__ out_sr,
    float* __restrict__ out_ov,
    int* __restrict__ out_bad
) {
    __shared__ float sx[MAX_FREE];
    __shared__ float sy[MAX_FREE];
    __shared__ float st[MAX_FREE];
    __shared__ float sc[MAX_FREE];
    __shared__ float ss[MAX_FREE];
    __shared__ float red[2];

    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    uint32_t rng = wang_hash(base_seed ^ (uint32_t)(bid * 1664525u + tid * 1013904223u + 23u));
    uint32_t brng = wang_hash(base_seed ^ (uint32_t)(bid * 2246822519u + 3266489917u + round_idx * 977u));

    const float fpx = (float)px;
    const float fpy = (float)py;
    const int u_rem = w_int * py + sr * px;
    const float f_lb = fmaxf(0.01f, (float)(m - u_rem) / fpy + 0.001f);
    const float W_min = (float)w_int + f_lb;
    float W = w_init;

    // Seed diversity: 75% Pythagorean chain lattice (ff=0 from iter 0!), 25% random fluid
    const bool use_pyth = ((bid & 3) != 3);
    const float th_star = -2.0f * atan2f(fpx, fpy);
    const float dth_b = (float)(((bid >> 2) % 9) - 4) * 1.1f * (PI_F / 180.0f);
    const float th_chain = th_star + dth_b;
    const float c_ch = cosf(th_chain);
    const float s_ch = sinf(th_chain);
    const float a2x = fpx / fpy;
    const float x_mid = 0.5f * (W + (float)(sr * px) / fpy);
    const int base_cnt = m / py;
    const int rem_cnt = m % py;
    const int rot = (bid >> 5) % py;
    const float phase_u = rng_uni(brng);
    const float phase_v = rng_uni(brng);

    if (tid < m) {
        float px_i, py_i, pt_i;
        if (use_pyth) {
            int r = 0, c = tid, cnt = base_cnt;
            for (int rr = 0; rr < py; ++rr) {
                int rc = base_cnt + ((((rr + rot) % py) < rem_cnt) ? 1 : 0);
                if (c < rc) { r = rr; cnt = rc; break; }
                c -= rc;
            }
            uint32_t crng = wang_hash(brng ^ (uint32_t)(r * 747796405u + 2891336453u));
            float s_r = (phase_u - 0.5f) * 0.9f + rng_sym(crng) * 0.35f;
            float u = (float)c - 0.5f * (float)(cnt - 1) + s_r;
            float y_base = 0.15f + 0.70f * phase_v;
            px_i = x_mid + (float)r * a2x + u * c_ch + rng_sym(rng) * 0.015f;
            py_i = y_base + (float)r + u * s_ch + rng_sym(rng) * 0.015f;
            pt_i = wrap_pi4(th_chain + rng_sym(rng) * 0.015f);
        } else {
            float ry = rng_uni(rng) * fpy;
            int ri = min(py - 1, max(0, (int)floorf(ry)));
            float base_xl = (float)floor_div_i(ri * px, py);
            float local_w = W + (float)(floor_div_i((ri + sr) * px, py) - floor_div_i(ri * px, py));
            px_i = base_xl + 0.5f + rng_uni(rng) * fmaxf(local_w - 1.0f, 0.2f);
            py_i = ry;
            pt_i = rng_sym(rng) * (0.25f * PI_F);
        }
        while (py_i < 0.0f) { py_i += fpy; px_i += fpx; }
        while (py_i >= fpy) { py_i -= fpy; px_i -= fpx; }
        sx[tid] = px_i; sy[tid] = py_i; st[tid] = pt_i;
        __sincosf(pt_i, &ss[tid], &sc[tid]);
    }
    __syncthreads();

    const float st_b_fluid[5]   = {0.05f, 0.45f, 0.85f, 0.96f, 1.00f};
    const float st_tau_fluid[5] = {0.025f, 0.012f, 0.004f, 0.0012f, 0.00025f};
    const float st_b_pyth[5]    = {0.75f, 0.90f, 0.97f, 1.00f, 1.00f};
    const float st_tau_pyth[5]  = {0.010f, 0.004f, 0.0015f, 0.0005f, 0.00018f};
    const int   st_it[5]        = {500,   700,   1000,  1200,  1400};

    float vx = 0.0f, vy = 0.0f, vt = 0.0f;
    float fx = 0.0f, fy = 0.0f, ft = 0.0f;
    float i_ov = 0.0f;
    float final_ov = 1.0f;

    for (int stg = 0; stg < 5; ++stg) {
        float b = use_pyth ? st_b_pyth[stg] : st_b_fluid[stg];
        float tau = use_pyth ? st_tau_pyth[stg] : st_tau_fluid[stg];
        int iters = st_it[stg];
        float dt = 0.012f;
        float alpha = 0.12f;
        int n_pos = 0;
        vx = vy = vt = 0.0f;

        compute_periodic_forces(m, px, py, w_int, dy_mode, sr, W, b, tau, sx, sy, sc, ss, fx, fy, ft, i_ov);

        for (int it = 0; it < iters; ++it) {
            float p_loc = (tid < m) ? (vx * fx + vy * fy + vt * ft) : 0.0f;
            float v2_loc = (tid < m) ? (vx * vx + vy * vy + vt * vt) : 0.0f;
            float f2_loc = (tid < m) ? (fx * fx + fy * fy + ft * ft) : 0.0f;
            float P = block_reduce_sum(p_loc, red);
            float v2 = block_reduce_sum(v2_loc, red);
            float f2 = block_reduce_sum(f2_loc, red);

            if (P > 0.0f) {
                float scale = (f2 > 1e-18f) ? sqrtf(v2 / f2) : 0.0f;
                float om = 1.0f - alpha;
                if (tid < m) {
                    vx = om * vx + alpha * scale * fx;
                    vy = om * vy + alpha * scale * fy;
                    vt = om * vt + alpha * scale * ft;
                }
                ++n_pos;
                if (n_pos > 5) {
                    dt = fminf(dt * 1.1f, 0.032f);
                    alpha *= 0.99f;
                }
            } else {
                vx = vy = vt = 0.0f;
                dt = fmaxf(dt * 0.5f, 1e-4f);
                alpha = 0.12f;
                n_pos = 0;
            }

            const float half_dt = 0.5f * dt;
            if (tid < m) {
                vx += half_dt * fx;
                vy += half_dt * fy;
                vt += half_dt * ft * 1.6f;

                float dx = dt * vx;
                float dy = dt * vy;
                float dth = dt * vt;
                float mag = sqrtf(dx * dx + dy * dy);
                if (mag > 0.075f) {
                    float s = 0.075f / mag;
                    dx *= s; dy *= s;
                }
                dth = fminf(fmaxf(dth, -0.09f), 0.09f);

                float nx = sx[tid] + dx;
                float ny = sy[tid] + dy;
                float nt = wrap_pi4(st[tid] + dth);
                if (!isfinite(nx) || !isfinite(ny) || !isfinite(nt)) {
                    nx = sx[tid]; ny = sy[tid]; nt = st[tid];
                    vx = vy = vt = 0.0f;
                }
                while (ny < 0.0f) { ny += fpy; nx += fpx; }
                while (ny >= fpy) { ny -= fpy; nx -= fpx; }
                sx[tid] = nx; sy[tid] = ny; st[tid] = nt;
                __sincosf(nt, &ss[tid], &sc[tid]);
            }
            __syncthreads();

            compute_periodic_forces(m, px, py, w_int, dy_mode, sr, W, b, tau, sx, sy, sc, ss, fx, fy, ft, i_ov);

            if (tid < m) {
                vx += half_dt * fx;
                vy += half_dt * fy;
                vt += half_dt * ft * 1.6f;
            }

            if ((stg >= 1 && stg <= 3) && ((it + 1) % 50 == 0)) {
                float mx_ov = block_reduce_max(i_ov, red);
                if (mx_ov < 0.004f) {
                    W = fmaxf(W_min, W - 0.008f);
                } else if (mx_ov > 0.020f) {
                    W = fminf(w_init + 0.25f, W + 0.004f);
                }
            } else if (stg == 4 && it < iters - 300 && ((it + 1) % 60 == 0)) {
                float mx_ov = block_reduce_max(i_ov, red);
                if (mx_ov < 0.0008f) {
                    W = fmaxf(W_min, W - 0.003f);
                } else if (mx_ov > 0.0008f) {
                    W = fminf(w_init + 0.30f, W + 0.003f);
                }
            }
        }
        if (stg == 4) {
            float tau_fin = use_pyth ? st_tau_pyth[4] : st_tau_fluid[4];
            compute_periodic_forces(m, px, py, w_int, dy_mode, sr, W, 1.0f, tau_fin, sx, sy, sc, ss, fx, fy, ft, i_ov);
            final_ov = block_reduce_max(i_ov, red);
        }
    }

    int bad_loc = 0;
    if (tid < m) {
        float ox = sx[tid], oy = sy[tid], ot = st[tid];
        if (!isfinite(ox) || !isfinite(oy) || !isfinite(ot)) {
            bad_loc = 1; ox = 0.0f; oy = 0.0f; ot = 0.0f;
        }
        size_t off = ((size_t)bid * m + tid) * 3;
        out_xyz[off + 0] = ox;
        out_xyz[off + 1] = oy;
        out_xyz[off + 2] = ot;
    }
    if (tid == 0) {
        out_W[bid] = W;
        out_sr[bid] = sr;
        out_ov[bid] = final_ov;
        out_bad[bid] = bad_loc;
    }
}

struct KeptCell {
    double rank;
    double W;
    uint32_t sr;
    float ov;
    std::vector<double> xyz; // m * 3
};

int main(int argc, char** argv) {
    int px = 0, py = 0, w_int = 0, sr = 0, m = 0, dy_mode = 0, rounds = 8, keep = 48;
    float w_init = 0.0f;
    uint64_t seed = 2101;
    const char* out_path = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--px") == 0 && i + 1 < argc) px = atoi(argv[++i]);
        else if (strcmp(argv[i], "--py") == 0 && i + 1 < argc) py = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w") == 0 && i + 1 < argc) w_int = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sr") == 0 && i + 1 < argc) sr = atoi(argv[++i]);
        else if (strcmp(argv[i], "--m") == 0 && i + 1 < argc) m = atoi(argv[++i]);
        else if (strcmp(argv[i], "--dy-mode") == 0 && i + 1 < argc) dy_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--w-init") == 0 && i + 1 < argc) w_init = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--keep") == 0 && i + 1 < argc) keep = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
    }
    if (py <= 0 || py > 8 || sr < 0 || sr >= py || m <= 0 || m > MAX_FREE || w_int <= 0 || !out_path) {
        fprintf(stderr, "Usage: %s --px <P_x> --py <1..8> --w <w_int> --sr <0..py-1> --m <1..64> --dy-mode <0|1> --w-init <W0> --rounds <R> --keep <K> --seed <S> --out <pstr.bin>\n", argv[0]);
        return 1;
    }
    if (w_init <= (float)w_int) w_init = (float)w_int + 0.85f;

    // MANDATORY GPU 0 RTX 5060 Ti safety guard
    cudaSetDevice(0);
    cudaDeviceProp prop{};
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess || strstr(prop.name, "5060") == nullptr) {
        fprintf(stderr, "ABORT: GPU 0 is '%s', expected RTX 5060!\n", err == cudaSuccess ? prop.name : cudaGetErrorString(err));
        return 2;
    }

    size_t xyz_sz = (size_t)BATCH_BLOCKS * m * 3;
    float *d_xyz, *d_W, *d_ov;
    int *d_sr, *d_bad;
    cudaMalloc(&d_xyz, xyz_sz * sizeof(float));
    cudaMalloc(&d_W, BATCH_BLOCKS * sizeof(float));
    cudaMalloc(&d_ov, BATCH_BLOCKS * sizeof(float));
    cudaMalloc(&d_sr, BATCH_BLOCKS * sizeof(int));
    cudaMalloc(&d_bad, BATCH_BLOCKS * sizeof(int));

    std::vector<float> h_xyz(xyz_sz), h_W(BATCH_BLOCKS), h_ov(BATCH_BLOCKS);
    std::vector<int> h_sr(BATCH_BLOCKS), h_bad(BATCH_BLOCKS);
    std::vector<KeptCell> kept;
    kept.reserve(keep + BATCH_BLOCKS);

    int feas_cnt = 0, near_cnt = 0, bad_cnt = 0;
    double best_W = 1e9;
    float min_ov = 1e9f;

    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < rounds; ++r) {
        uint32_t rseed = (uint32_t)((seed ^ (uint64_t)r * 0x9E3779B97F4A7C15ULL) & 0xFFFFFFFFu);
        periodic_forge_kernel<<<BATCH_BLOCKS, BLOCK_SIZE>>>(
            px, py, w_int, m, dy_mode, sr, w_init, r, rseed, d_xyz, d_W, d_sr, d_ov, d_bad
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA launch error: %s\n", cudaGetErrorString(err));
            return 4;
        }
        cudaMemcpy(h_xyz.data(), d_xyz, xyz_sz * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_W.data(), d_W, BATCH_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_ov.data(), d_ov, BATCH_BLOCKS * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_sr.data(), d_sr, BATCH_BLOCKS * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bad.data(), d_bad, BATCH_BLOCKS * sizeof(int), cudaMemcpyDeviceToHost);

        for (int b = 0; b < BATCH_BLOCKS; ++b) {
            float ov = h_ov[b];
            float W = h_W[b];
            if (h_bad[b] || !std::isfinite(ov) || !std::isfinite(W)) { ++bad_cnt; continue; }
            if (ov < min_ov) min_ov = ov;
            if (ov < 1e-4f) ++feas_cnt;
            if (ov < 0.012f) {
                ++near_cnt;
                if (W < best_W) best_W = W;
            }
            double rank = (ov <= 0.012f) ? ((double)W + 15.0 * (double)ov) : (100.0 + (double)ov);
            if ((int)kept.size() < keep * 2 || rank < kept.back().rank) {
                KeptCell kc;
                kc.rank = rank;
                kc.W = (double)W;
                kc.sr = (uint32_t)h_sr[b];
                kc.ov = ov;
                kc.xyz.resize((size_t)m * 3);
                size_t off = (size_t)b * m * 3;
                for (int i = 0; i < m * 3; ++i) kc.xyz[i] = (double)h_xyz[off + i];
                kept.push_back(std::move(kc));
            }
        }
        std::sort(kept.begin(), kept.end(), [](const KeptCell& a, const KeptCell& b) { return a.rank < b.rank; });
        if ((int)kept.size() > keep) kept.resize(keep);
    }

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int total_reps = rounds * BATCH_BLOCKS;
    double best_f = best_W < 1e8 ? (best_W - (double)w_int) : -1.0;
    int u_rem = w_int * py + sr * px;
    int g_true = m - u_rem;
    printf("[gpu-pstr] P=(%d,%d) w=%d sr=%d u=%d m=%d g=%d dy=%d rounds=%d reps=%d (%.1f reps/s) | feas(<1e-4)=%d near(<0.012)=%d best_W=%.5f (f=%.5f) min_ov=%.6f bad=%d | %.2fs\n",
           px, py, w_int, sr, u_rem, m, g_true, dy_mode, rounds, total_reps, total_reps / fmax(elapsed, 1e-6),
           feas_cnt, near_cnt, best_W < 1e8 ? best_W : -1.0, best_f, min_ov, bad_cnt, elapsed);
    fflush(stdout);

    FILE* fp = fopen(out_path, "wb");
    if (!fp) { fprintf(stderr, "Failed to open %s\n", out_path); return 5; }
    uint32_t magic = PSTR_MAGIC;
    int32_t ipx = px, ipy = py;
    uint32_t uw = (uint32_t)w_int, um = (uint32_t)m, udy = (uint32_t)dy_mode, ucnt = (uint32_t)kept.size();
    fwrite(&magic, 4, 1, fp);
    fwrite(&ipx, 4, 1, fp);
    fwrite(&ipy, 4, 1, fp);
    fwrite(&uw, 4, 1, fp);
    fwrite(&um, 4, 1, fp);
    fwrite(&udy, 4, 1, fp);
    fwrite(&ucnt, 4, 1, fp);
    for (const auto& kc : kept) {
        fwrite(&kc.W, 8, 1, fp);
        fwrite(&kc.sr, 4, 1, fp);
        fwrite(&kc.ov, 4, 1, fp);
        fwrite(kc.xyz.data(), sizeof(double), kc.xyz.size(), fp);
    }
    fclose(fp);

    cudaFree(d_xyz); cudaFree(d_W); cudaFree(d_ov); cudaFree(d_sr); cudaFree(d_bad);
    return 0;
}
