// Blackwell sm_120 (RTX 5060 Ti) Parallel Pocket Large-Neighborhood Search (LNS).
// Stage 1: Outer crystal tethered (pin_w=1) while localized pocket (pin_w=0) melts via
//          area-preserving rounded-square continuation (b: 0 -> 1) + Langevin kicks.
// Stage 2: Full-packing unpinned exact FIRE quench (b=1, k_pin=0, k_pair 28->120) + L squeeze.
// Safety rule: ALWAYS pins to GPU 0 and aborts if device 0 is not an RTX 5060.
//
// Input binary format (seeds.bin):
//   int32 batch_size, int32 n, int32 stage1_steps, int32 stage2_steps, int32 num_stages
//   float k_pin, float temp_init, float eff_side, uint32 base_seed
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
#include <cstdint>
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

__device__ __forceinline__ float block_reduce_sum(float val, float* red) {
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

__device__ void compute_lns_forces(
    int n,
    int n_tiles,
    float b_rigid,
    float eff_side,
    float half_l,
    float k_pair,
    float k_wall,
    float k_pin,
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ st,
    const float* __restrict__ sc,
    const float* __restrict__ ss,
    const float px[MAX_OWN],
    const float py[MAX_OWN],
    const float pt[MAX_OWN],
    const float pw[MAX_OWN],
    float fx[MAX_OWN],
    float fy[MAX_OWN],
    float ft[MAX_OWN],
    float &local_max_ov,
    float &local_max_wv,
    int &local_bad
) {
    const float w_disk = 1.0f - b_rigid;
    const float w_sat = b_rigid;
    const float d_disk = eff_side * (1.0f + 0.128379167f * w_disk);
    const float d_disk2 = d_disk * d_disk;
    const float h = 0.5f * eff_side;
    const float hb = 0.5f * b_rigid;
    const float rc = 0.5f * w_disk;
    const float max_d2 = fmaxf(d_disk2, eff_side * eff_side * 2.04f);

    local_max_ov = 0.0f;
    local_max_wv = 0.0f;
    local_bad = 0;

    int tid = threadIdx.x;
    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i >= n) break;

        float xi = sx[i], yi = sy[i], ti = st[i], ci = sc[i], si = ss[i];
        if (!isfinite(xi) || !isfinite(yi) || !isfinite(ti)) {
            local_bad = 1;
            fx[m] = fy[m] = ft[m] = 0.0f;
            continue;
        }

        float afx = 0.0f, afy = 0.0f, aft = 0.0f;

        // 1. Box wall forces inside [-half_l, +half_l]^2
        float r_ext = hb * (fabsf(ci) + fabsf(si)) + rc;
        float dr_dt = hb * (-sgnf_soft(ci) * si + sgnf_soft(si) * ci);

        float v0 = r_ext - xi - half_l;
        if (v0 > 0.0f) { afx += k_wall * v0; aft -= k_wall * v0 * dr_dt; local_max_wv = fmaxf(local_max_wv, v0); }
        float v1 = xi + r_ext - half_l;
        if (v1 > 0.0f) { afx -= k_wall * v1; aft -= k_wall * v1 * dr_dt; local_max_wv = fmaxf(local_max_wv, v1); }
        float v2 = r_ext - yi - half_l;
        if (v2 > 0.0f) { afy += k_wall * v2; aft -= k_wall * v2 * dr_dt; local_max_wv = fmaxf(local_max_wv, v2); }
        float v3 = yi + r_ext - half_l;
        if (v3 > 0.0f) { afy -= k_wall * v3; aft -= k_wall * v3 * dr_dt; local_max_wv = fmaxf(local_max_wv, v3); }

        // 2. Pairwise blended disk + exact 4-axis SAT forces
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float dx = sx[j] - xi;
            float dy = sy[j] - yi;
            float d2 = dx * dx + dy * dy;
            if (d2 >= max_d2) continue;

            if (w_disk > 1e-4f && d2 < d_disk2) {
                float dist = sqrtf(fmaxf(d2, 1e-10f));
                float ovd = d_disk - dist;
                float fmag = -k_pair * w_disk * ovd / dist;
                afx += fmag * dx;
                afy += fmag * dy;
            }

            if (w_sat > 1e-4f) {
                float cj = sc[j], sj = ss[j];
                float cdt = cj * ci + sj * si;
                float sdt = sj * ci - cj * si;
                float limit = h * (1.0f + fabsf(cdt) + fabsf(sdt));

                float p0 = dx * ci + dy * si;
                float o0 = limit - fabsf(p0);
                if (o0 <= 0.0f) continue;

                float p1 = -dx * si + dy * ci;
                float o1 = limit - fabsf(p1);
                if (o1 <= 0.0f) continue;

                float p2 = dx * cj + dy * sj;
                float o2 = limit - fabsf(p2);
                if (o2 <= 0.0f) continue;

                float p3 = -dx * sj + dy * cj;
                float o3 = limit - fabsf(p3);
                if (o3 <= 0.0f) continue;

                float d = o0;
                int k_best = 0;
                if (o1 < d) { d = o1; k_best = 1; }
                if (o2 < d) { d = o2; k_best = 2; }
                if (o3 < d) { d = o3; k_best = 3; }

                local_max_ov = fmaxf(local_max_ov, d);
                float scale = -k_pair * w_sat * d;
                float dlim_dt = h * (sgnf_soft(cdt) * sdt - sgnf_soft(sdt) * cdt);

                if (k_best == 0) {
                    float sp = sgnf(p0);
                    afx += scale * sp * ci;
                    afy += scale * sp * si;
                    aft += scale * (dlim_dt - sp * p1);
                } else if (k_best == 1) {
                    float sp = sgnf(p1);
                    afx += scale * (-sp * si);
                    afy += scale * (sp * ci);
                    aft += scale * (dlim_dt + sp * p0);
                } else if (k_best == 2) {
                    float sp = sgnf(p2);
                    afx += scale * sp * cj;
                    afy += scale * sp * sj;
                    aft += scale * dlim_dt;
                } else {
                    float sp = sgnf(p3);
                    afx += scale * (-sp * sj);
                    afy += scale * (sp * cj);
                    aft += scale * dlim_dt;
                }
            }
        }

        // 3. Outer-crystal tether force (active in Stage 1 only)
        if (k_pin > 0.0f && pw[m] > 0.0f) {
            float kp = k_pin * pw[m];
            afx -= kp * (xi - px[m]);
            afy -= kp * (yi - py[m]);
            aft -= kp * (ti - pt[m]);
        }

        fx[m] = afx;
        fy[m] = afy;
        ft[m] = aft * 0.25f;
    }
}

__global__ void gpu_lns_kernel(
    int batch_size, int n, int stage1_steps, int stage2_steps, int num_stages,
    float k_pin_init, float temp_init, float eff_side, uint32_t base_seed,
    const float* __restrict__ d_Li,
    const float* __restrict__ d_Lm,
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_t,
    const float* __restrict__ d_pin,
    float* __restrict__ d_oL,
    float* __restrict__ d_oov,
    float* __restrict__ d_ox,
    float* __restrict__ d_oy,
    float* __restrict__ d_ot
) {
    int b = blockIdx.x;
    if (b >= batch_size) return;
    int tid = threadIdx.x;
    int n_tiles = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    size_t base = (size_t)b * n;

    __shared__ float sx[MAX_N], sy[MAX_N], st[MAX_N], sc[MAX_N], ss[MAX_N];
    __shared__ float red[32];
    __shared__ float s_L, s_dt, s_alpha, s_best_L, s_best_ov;
    __shared__ int s_npos, s_bad, s_save_best;

    float vx[MAX_OWN], vy[MAX_OWN], vt[MAX_OWN];
    float fx[MAX_OWN], fy[MAX_OWN], ft[MAX_OWN];
    float px[MAX_OWN], py[MAX_OWN], pt[MAX_OWN], pw[MAX_OWN];
    float bx[MAX_OWN], by[MAX_OWN], bt[MAX_OWN];

    for (int m = 0; m < n_tiles; ++m) {
        vx[m] = vy[m] = vt[m] = 0.0f;
        fx[m] = fy[m] = ft[m] = 0.0f;
        int i = tid + m * BLOCK_SIZE;
        if (i < n) {
            float xi = d_x[base + i], yi = d_y[base + i], ti = d_t[base + i];
            sx[i] = xi; sy[i] = yi; st[i] = ti;
            __sincosf(ti, &ss[i], &sc[i]);
            px[m] = xi; py[m] = yi; pt[m] = ti;
            pw[m] = d_pin[base + i];
            bx[m] = xi; by[m] = yi; bt[m] = ti;
        } else {
            px[m] = py[m] = pt[m] = pw[m] = 0.0f;
            bx[m] = by[m] = bt[m] = 0.0f;
        }
    }
    __syncthreads();

    float L_init = d_Li[b];
    float L_min = d_Lm[b];
    if (tid == 0) {
        s_L = L_init;
        s_dt = 0.025f;
        s_alpha = 0.1f;
        s_npos = 0;
        s_best_L = 1e30f;
        s_best_ov = 1e30f;
        s_bad = 0;
        s_save_best = 0;
    }
    __syncthreads();

    uint32_t rng = wang_hash(base_seed ^ ((uint32_t)(b * BLOCK_SIZE + tid + 1) * 0x9E3779B9u));

    // ---- STAGE 1: Tethered Pocket Melt via Rounded-Square Continuation (b: 0 -> 1) ----
    int stages = max(1, num_stages);
    int steps_per_stage = max(1, stage1_steps / stages);
    float l_ov = 0.0f, l_wv = 0.0f;
    int l_bad = 0;

    for (int stg = 0; stg < stages; ++stg) {
        float frac = (stages > 1) ? ((float)stg / (float)(stages - 1)) : 1.0f;
        float b_rigid = frac;
        float k_pair = 2.0f + 26.0f * frac;
        float k_wall = 4.0f + 38.0f * frac;
        float stage_T = temp_init * (1.0f - frac) * (1.0f - frac);
        float dt = 0.024f * (1.0f - 0.35f * frac);
        float damp = 0.86f + 0.08f * frac;

        for (int it = 0; it < steps_per_stage; ++it) {
            compute_lns_forces(
                n, n_tiles, b_rigid, eff_side, 0.5f * s_L, k_pair, k_wall, k_pin_init,
                sx, sy, st, sc, ss, px, py, pt, pw, fx, fy, ft, l_ov, l_wv, l_bad
            );
            float kick = sqrtf(fmaxf(stage_T, 0.0f) * dt);
            for (int m = 0; m < n_tiles; ++m) {
                int i = tid + m * BLOCK_SIZE;
                if (i >= n) break;
                float mob = (pw[m] < 0.5f) ? 1.0f : 0.0f;
                vx[m] = damp * (vx[m] + fx[m] * dt) + mob * kick * rng_sym(rng);
                vy[m] = damp * (vy[m] + fy[m] * dt) + mob * kick * rng_sym(rng);
                vt[m] = damp * (vt[m] + ft[m] * dt) + mob * kick * 1.6f * rng_sym(rng);
                float dx = fminf(fmaxf(vx[m] * dt, -0.06f), 0.06f);
                float dy = fminf(fmaxf(vy[m] * dt, -0.06f), 0.06f);
                float dth = fminf(fmaxf(vt[m] * dt, -0.09f), 0.09f);
                float nx = sx[i] + dx, ny = sy[i] + dy, nt = st[i] + dth;
                sx[i] = nx; sy[i] = ny; st[i] = nt;
                __sincosf(nt, &ss[i], &sc[i]);
            }
            __syncthreads();
        }
    }

    // ---- STAGE 2: Full-Packing Unpinned Exact FIRE Quench (b=1, k_pin=0) + L Squeeze ----
    for (int m = 0; m < n_tiles; ++m) vx[m] = vy[m] = vt[m] = 0.0f;
    if (tid == 0) {
        s_dt = 0.008f;
        s_alpha = 0.1f;
        s_npos = 0;
    }
    __syncthreads();

    compute_lns_forces(
        n, n_tiles, 1.0f, eff_side, 0.5f * s_L, 28.0f, 42.0f, 0.0f,
        sx, sy, st, sc, ss, px, py, pt, pw, fx, fy, ft, l_ov, l_wv, l_bad
    );
    __syncthreads();

    for (int it = 0; it < stage2_steps; ++it) {
        float frac2 = (stage2_steps > 1) ? ((float)it / (float)(stage2_steps - 1)) : 1.0f;
        float k_pair = 28.0f + 92.0f * frac2;
        float k_wall = 42.0f + 138.0f * frac2;
        float dt = s_dt;
        float alpha = s_alpha;
        float max_xy = fmaxf(0.012f, 0.028f * (1.0f - 0.6f * frac2));
        float max_t = fmaxf(0.018f, 0.042f * (1.0f - 0.6f * frac2));

        // 1. Euler step
        for (int m = 0; m < n_tiles; ++m) {
            int i = tid + m * BLOCK_SIZE;
            if (i >= n) break;
            vx[m] += fx[m] * dt;
            vy[m] += fy[m] * dt;
            vt[m] += ft[m] * dt;
            float dx = fminf(fmaxf(vx[m] * dt, -max_xy), max_xy);
            float dy = fminf(fmaxf(vy[m] * dt, -max_xy), max_xy);
            float dth = fminf(fmaxf(vt[m] * dt, -max_t), max_t);
            float nx = sx[i] + dx, ny = sy[i] + dy, nt = st[i] + dth;
            sx[i] = nx; sy[i] = ny; st[i] = nt;
            __sincosf(nt, &ss[i], &sc[i]);
        }
        __syncthreads();

        // 2. Forces at new positions
        compute_lns_forces(
            n, n_tiles, 1.0f, eff_side, 0.5f * s_L, k_pair, k_wall, 0.0f,
            sx, sy, st, sc, ss, px, py, pt, pw, fx, fy, ft, l_ov, l_wv, l_bad
        );

        // 3. Bitzek et al. (2006) FIRE update
        float p_loc = 0.0f, fn_loc = 0.0f, vn_loc = 0.0f;
        for (int m = 0; m < n_tiles; ++m) {
            int i = tid + m * BLOCK_SIZE;
            if (i >= n) break;
            p_loc += fx[m] * vx[m] + fy[m] * vy[m] + ft[m] * vt[m];
            fn_loc += fx[m] * fx[m] + fy[m] * fy[m] + ft[m] * ft[m];
            vn_loc += vx[m] * vx[m] + vy[m] * vy[m] + vt[m] * vt[m];
        }
        float P = block_reduce_sum(p_loc, red);
        float fn2 = block_reduce_sum(fn_loc, red);
        float vn2 = block_reduce_sum(vn_loc, red);
        if (tid == 0) {
            if (P > 0.0f) {
                s_npos++;
                if (s_npos > 5) {
                    s_dt = fminf(s_dt * 1.1f, 0.035f);
                    s_alpha *= 0.99f;
                }
            } else {
                s_npos = 0;
                s_dt = fmaxf(s_dt * 0.5f, 1e-4f);
                s_alpha = 0.1f;
            }
        }
        __syncthreads();
        if (P <= 0.0f) {
            for (int m = 0; m < n_tiles; ++m) vx[m] = vy[m] = vt[m] = 0.0f;
        } else if (fn2 > 1e-18f && vn2 > 1e-18f) {
            float c1 = 1.0f - alpha;
            float c2 = alpha * sqrtf(vn2 / fn2);
            for (int m = 0; m < n_tiles; ++m) {
                vx[m] = c1 * vx[m] + c2 * fx[m];
                vy[m] = c1 * vy[m] + c2 * fy[m];
                vt[m] = c1 * vt[m] + c2 * ft[m];
            }
        }

        // 4. Periodic check & gentle L squeeze
        if ((it & 63) == 63 || it + 1 == stage2_steps) {
            float max_ov = block_reduce_max(fmaxf(l_ov, l_wv), red);
            float bad_s = block_reduce_sum((float)l_bad, red);
            if (tid == 0) {
                s_save_best = 0;
                if (bad_s > 0.5f) {
                    s_bad = 1;
                } else {
                    bool is_f = (max_ov < 8e-5f);
                    bool was_f = (s_best_ov < 8e-5f);
                    if ((is_f && (!was_f || s_L < s_best_L)) || (!is_f && !was_f && max_ov < s_best_ov)) {
                        s_best_ov = max_ov;
                        s_best_L = s_L;
                        s_save_best = 1;
                    }
                    if (is_f && s_L > L_min + 1e-5f) {
                        s_L = fmaxf(L_min, s_L - 0.0012f);
                    }
                }
            }
            __syncthreads();
            if (s_bad) break;
            if (s_save_best) {
                for (int m = 0; m < n_tiles; ++m) {
                    int i = tid + m * BLOCK_SIZE;
                    if (i < n) { bx[m] = sx[i]; by[m] = sy[i]; bt[m] = st[i]; }
                }
            }
        }
    }

    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i < n) { d_ox[base + i] = bx[m]; d_oy[base + i] = by[m]; d_ot[base + i] = bt[m]; }
    }
    if (tid == 0) {
        d_oL[b] = s_bad ? 1e30f : s_best_L;
        d_oov[b] = s_bad ? 1e30f : s_best_ov;
    }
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
    int32_t batch_size = 0, n = 0, s1 = 0, s2 = 0, num_stages = 0;
    float k_pin = 35.0f, temp_init = 0.03f, eff_side = 1.00012f;
    uint32_t base_seed = 0u;
    if (fread(&batch_size, 4, 1, fin) != 1 || fread(&n, 4, 1, fin) != 1 ||
        fread(&s1, 4, 1, fin) != 1 || fread(&s2, 4, 1, fin) != 1 ||
        fread(&num_stages, 4, 1, fin) != 1 || fread(&k_pin, 4, 1, fin) != 1 ||
        fread(&temp_init, 4, 1, fin) != 1 || fread(&eff_side, 4, 1, fin) != 1 ||
        fread(&base_seed, 4, 1, fin) != 1) {
        fprintf(stderr, "Bad seeds.bin header\n"); return 1;
    }
    if (batch_size <= 0 || n <= 0 || n > MAX_N || s1 <= 0 || s2 <= 0) {
        fprintf(stderr, "Invalid dims\n"); return 1;
    }

    size_t tot_sq = (size_t)batch_size * n;
    std::vector<float> h_Li(batch_size), h_Lm(batch_size);
    std::vector<float> h_x(tot_sq), h_y(tot_sq), h_t(tot_sq), h_p(tot_sq);
    for (int b = 0; b < batch_size; ++b) {
        size_t off = (size_t)b * n;
        if (fread(&h_Li[b], 4, 1, fin) != 1 || fread(&h_Lm[b], 4, 1, fin) != 1 ||
            fread(h_x.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_y.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_t.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_p.data() + off, 4, n, fin) != (size_t)n) {
            fprintf(stderr, "Short read at item %d\n", b); return 1;
        }
    }
    fclose(fin);

    float *d_Li, *d_Lm, *d_x, *d_y, *d_t, *d_p, *d_oL, *d_oov, *d_ox, *d_oy, *d_ot;
    check_cuda(cudaMalloc(&d_Li, batch_size * 4), "mLi"); check_cuda(cudaMalloc(&d_Lm, batch_size * 4), "mLm");
    check_cuda(cudaMalloc(&d_x, tot_sq * 4), "mx"); check_cuda(cudaMalloc(&d_y, tot_sq * 4), "my");
    check_cuda(cudaMalloc(&d_t, tot_sq * 4), "mt"); check_cuda(cudaMalloc(&d_p, tot_sq * 4), "mp");
    check_cuda(cudaMalloc(&d_oL, batch_size * 4), "moL"); check_cuda(cudaMalloc(&d_oov, batch_size * 4), "moov");
    check_cuda(cudaMalloc(&d_ox, tot_sq * 4), "mox"); check_cuda(cudaMalloc(&d_oy, tot_sq * 4), "moy"); check_cuda(cudaMalloc(&d_ot, tot_sq * 4), "mot");

    check_cuda(cudaMemcpy(d_Li, h_Li.data(), batch_size * 4, cudaMemcpyHostToDevice), "cLi");
    check_cuda(cudaMemcpy(d_Lm, h_Lm.data(), batch_size * 4, cudaMemcpyHostToDevice), "cLm");
    check_cuda(cudaMemcpy(d_x, h_x.data(), tot_sq * 4, cudaMemcpyHostToDevice), "cx");
    check_cuda(cudaMemcpy(d_y, h_y.data(), tot_sq * 4, cudaMemcpyHostToDevice), "cy");
    check_cuda(cudaMemcpy(d_t, h_t.data(), tot_sq * 4, cudaMemcpyHostToDevice), "ct");
    check_cuda(cudaMemcpy(d_p, h_p.data(), tot_sq * 4, cudaMemcpyHostToDevice), "cp");

    auto t0 = std::chrono::steady_clock::now();
    gpu_lns_kernel<<<batch_size, BLOCK_SIZE>>>(
        batch_size, n, s1, s2, num_stages, k_pin, temp_init, eff_side, base_seed,
        d_Li, d_Lm, d_x, d_y, d_t, d_p, d_oL, d_oov, d_ox, d_oy, d_ot
    );
    check_cuda(cudaGetLastError(), "kernel launch");
    check_cuda(cudaDeviceSynchronize(), "kernel sync");
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> h_oL(batch_size), h_oov(batch_size), h_ox(tot_sq), h_oy(tot_sq), h_ot(tot_sq);
    check_cuda(cudaMemcpy(h_oL.data(), d_oL, batch_size * 4, cudaMemcpyDeviceToHost), "coL");
    check_cuda(cudaMemcpy(h_oov.data(), d_oov, batch_size * 4, cudaMemcpyDeviceToHost), "coov");
    check_cuda(cudaMemcpy(h_ox.data(), d_ox, tot_sq * 4, cudaMemcpyDeviceToHost), "cox");
    check_cuda(cudaMemcpy(h_oy.data(), d_oy, tot_sq * 4, cudaMemcpyDeviceToHost), "coy");
    check_cuda(cudaMemcpy(h_ot.data(), d_ot, tot_sq * 4, cudaMemcpyDeviceToHost), "cot");

    int feas = 0, near = 0, bad = 0;
    float min_ov = 1e30f, best_L = 1e30f;
    for (int b = 0; b < batch_size; ++b) {
        if (!std::isfinite(h_oL[b]) || !std::isfinite(h_oov[b]) || h_oov[b] > 1e8f) { bad++; continue; }
        if (h_oov[b] < min_ov) min_ov = h_oov[b];
        if (h_oov[b] < 1e-4f) { feas++; if (h_oL[b] < best_L) best_L = h_oL[b]; }
        if (h_oov[b] < 0.02f) near++;
    }
    printf(
        "LNS GPU=%s n=%d batch=%d s=%d+%d stg=%d kpin=%.1f T=%.3f dt=%.3fs (%.1f seeds/s) feas(<1e-4)=%d near(<.02)=%d bad=%d min_ov=%.6f best_L=%.6f\n",
        prop.name, n, batch_size, s1, s2, num_stages, k_pin, temp_init, dt,
        batch_size / std::max(dt, 1e-6), feas, near, bad, min_ov, feas > 0 ? best_L : -1.0f
    );

    FILE* fout = fopen(argv[2], "wb");
    if (!fout) { perror("open out.bin"); return 1; }
    for (int b = 0; b < batch_size; ++b) {
        size_t off = (size_t)b * n;
        fwrite(&h_oL[b], 4, 1, fout); fwrite(&h_oov[b], 4, 1, fout);
        fwrite(h_ox.data() + off, 4, n, fout); fwrite(h_oy.data() + off, 4, n, fout); fwrite(h_ot.data() + off, 4, n, fout);
    }
    fclose(fout);

    cudaFree(d_Li); cudaFree(d_Lm); cudaFree(d_x); cudaFree(d_y); cudaFree(d_t); cudaFree(d_p);
    cudaFree(d_oL); cudaFree(d_oov); cudaFree(d_ox); cudaFree(d_oy); cudaFree(d_ot);
    return 0;
}
