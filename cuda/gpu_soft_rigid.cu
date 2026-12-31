// Blackwell sm_120 (RTX 5060 Ti) Area-Preserving Soft-to-Rigid Continuation Packer.
// Sweeps corner roundedness b: b_start (equal-area soft disk, d=1.128) -> 1.0 (exact unit square)
// so squares glide smoothly into curved-fan variable-angle crystals without sharp-corner glass jamming.
// Safety rule: ALWAYS pins to GPU 0 and aborts if device 0 is not an RTX 5060.
//
// Input binary format (seeds.bin):
//   int32 batch_size, int32 n, int32 total_steps, int32 num_stages
//   float b_start, float temp_init, float eff_side, uint32 base_seed
//   For each item b in [0, batch_size):
//     float L_init, float L_min
//     float x[n], y[n], theta[n]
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

__device__ __forceinline__ float block_reduce_max(float val, float* red) {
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

// Blended area-preserving disk <-> exact SAT square forces.
// When b = 0: pure equal-area disk (diameter 1.12838 * eff_side, zero torque).
// When b = 1: exact unit square SAT (side eff_side).
// Also tracks exact unit-square max_ov (for b = 1 feasibility gating).
__device__ void compute_blended_forces(
    int n,
    int n_tiles,
    float b_rigid,
    float eff_side,
    float half_l,
    float k_pair,
    float k_wall,
    const float* __restrict__ sx,
    const float* __restrict__ sy,
    const float* __restrict__ sc,
    const float* __restrict__ ss,
    float fx[MAX_OWN],
    float fy[MAX_OWN],
    float ft[MAX_OWN],
    float &local_max_ov,
    float &local_max_wv,
    int &local_bad
) {
    const float w_disk = 1.0f - b_rigid;
    const float w_sat = b_rigid;
    const float d_disk = eff_side * (1.0f + 0.128379167f * w_disk); // sqrt(4/pi) = 1.12838
    const float d_disk2 = d_disk * d_disk;
    const float h = 0.5f * eff_side;
    const float hb = 0.5f * b_rigid;
    const float rc = 0.5f * w_disk; // rounded-square corner radius (box wall interpolation)
    const float max_d2 = fmaxf(d_disk2, eff_side * eff_side * 2.04f);

    local_max_ov = 0.0f;
    local_max_wv = 0.0f;
    local_bad = 0;

    int tid = threadIdx.x;
    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i >= n) break;

        float xi = sx[i], yi = sy[i], ci = sc[i], si = ss[i];
        if (!isfinite(xi) || !isfinite(yi) || !isfinite(ci) || !isfinite(si)) {
            local_bad = 1;
            fx[m] = fy[m] = ft[m] = 0.0f;
            continue;
        }

        float afx = 0.0f, afy = 0.0f, aft = 0.0f;

        // 1. Blended rounded-square box walls inside [-half_l, +half_l]^2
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

        // 2. Pairwise forces
        for (int j = 0; j < n; ++j) {
            if (j == i) continue;
            float dx = sx[j] - xi;
            float dy = sy[j] - yi;
            float d2 = dx * dx + dy * dy;
            if (d2 >= max_d2) continue;

            // (a) Equal-area soft disk repulsion
            if (w_disk > 1e-4f && d2 < d_disk2) {
                float dist = sqrtf(fmaxf(d2, 1e-10f));
                float ovd = d_disk - dist;
                float inv_d = 1.0f / dist;
                float fmag = -k_pair * w_disk * ovd * inv_d;
                afx += fmag * dx;
                afy += fmag * dy;
                if (w_sat < 0.05f) {
                    local_max_ov = fmaxf(local_max_ov, ovd);
                }
            }

            // (b) Exact 4-axis SAT square repulsion + orientation torque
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
        fx[m] = afx;
        fy[m] = afy;
        ft[m] = aft * 0.25f; // gentle rotational inertia scaling
    }
}

__global__ void soft_rigid_kernel(
    int batch_size, int n, int total_steps, int num_stages,
    float b_start, float temp_init, float eff_side, uint32_t base_seed,
    const float* __restrict__ d_Li,
    const float* __restrict__ d_Lm,
    const float* __restrict__ d_x,
    const float* __restrict__ d_y,
    const float* __restrict__ d_t,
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
    float bx[MAX_OWN], by[MAX_OWN], bt[MAX_OWN];
    for (int m = 0; m < n_tiles; ++m) {
        vx[m] = vy[m] = vt[m] = 0.0f;
        fx[m] = fy[m] = ft[m] = 0.0f;
        int i = tid + m * BLOCK_SIZE;
        if (i < n) {
            float xi = d_x[base + i], yi = d_y[base + i], ti = d_t[base + i];
            sx[i] = xi; sy[i] = yi; st[i] = ti;
            __sincosf(ti, &ss[i], &sc[i]);
            bx[m] = xi; by[m] = yi; bt[m] = ti;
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

    const int stages = max(1, num_stages);
    const int steps_per_stage = max(1, total_steps / stages);
    // Ramp b: b_start -> 1.0 over first 55% of stages; exact b=1.0 FIRE quench & squeeze over last 45%
    const int ramp_stages = max(1, (stages * 55) / 100);

    float prev_b = b_start;
    for (int stg = 0; stg < stages; ++stg) {
        float frac = (ramp_stages > 1) ? fminf(1.0f, (float)stg / (float)(ramp_stages - 1)) : 1.0f;
        float exact_frac = (stages > ramp_stages) ? fmaxf(0.0f, (float)(stg - ramp_stages) / (float)max(1, stages - ramp_stages - 1)) : 1.0f;
        float b_rigid = b_start + (1.0f - b_start) * frac;
        bool exact_stage = (b_rigid >= 0.9999f);
        float k_pair = exact_stage ? (25.0f + 95.0f * exact_frac) : (2.0f + 23.0f * frac);
        float k_wall = exact_stage ? (40.0f + 140.0f * exact_frac) : (4.0f + 36.0f * frac);
        float stage_T = (stg < ramp_stages) ? (temp_init * (1.0f - frac) * (1.0f - frac)) : 0.0f;
        bool use_langevin = (stage_T > 1e-5f);

        // Reset velocities when b steps significantly or entering exact quench
        if (stg == 0 || (b_rigid - prev_b) > 0.02f || (exact_stage && prev_b < 0.9999f)) {
            for (int m = 0; m < n_tiles; ++m) {
                vx[m] = vy[m] = vt[m] = 0.0f;
            }
            if (tid == 0) {
                s_dt = use_langevin ? 0.028f : 0.008f;
                s_alpha = 0.1f;
                s_npos = 0;
            }
            __syncthreads();
        }
        prev_b = b_rigid;

        // Initial force evaluation for this stage
        float l_ov = 0.0f, l_wv = 0.0f;
        int l_bad = 0;
        compute_blended_forces(n, n_tiles, b_rigid, eff_side, 0.5f * s_L, k_pair, k_wall, sx, sy, sc, ss, fx, fy, ft, l_ov, l_wv, l_bad);
        __syncthreads();

        for (int it = 0; it < steps_per_stage; ++it) {
            float dt = s_dt;
            float alpha = s_alpha;
            float max_step_xy = use_langevin ? 0.08f : (exact_stage ? fmaxf(0.012f, 0.030f * (1.0f - 0.6f * exact_frac)) : 0.04f);
            float max_step_t = use_langevin ? 0.12f : (exact_stage ? fmaxf(0.018f, 0.045f * (1.0f - 0.6f * exact_frac)) : 0.06f);

            // 1. Velocity-Verlet / Euler move
            for (int m = 0; m < n_tiles; ++m) {
                int i = tid + m * BLOCK_SIZE;
                if (i >= n) break;
                if (use_langevin) {
                    float kick = sqrtf(stage_T * dt);
                    float damp = 0.88f + 0.06f * frac;
                    vx[m] = damp * (vx[m] + fx[m] * dt) + kick * rng_sym(rng);
                    vy[m] = damp * (vy[m] + fy[m] * dt) + kick * rng_sym(rng);
                    vt[m] = damp * (vt[m] + ft[m] * dt) + kick * 1.6f * rng_sym(rng);
                } else {
                    vx[m] += fx[m] * dt;
                    vy[m] += fy[m] * dt;
                    vt[m] += ft[m] * dt;
                }
                float dx = fminf(fmaxf(vx[m] * dt, -max_step_xy), max_step_xy);
                float dy = fminf(fmaxf(vy[m] * dt, -max_step_xy), max_step_xy);
                float dth = fminf(fmaxf(vt[m] * dt, -max_step_t), max_step_t);
                float nx = sx[i] + dx;
                float ny = sy[i] + dy;
                float nt = st[i] + dth;
                sx[i] = nx; sy[i] = ny; st[i] = nt;
                __sincosf(nt, &ss[i], &sc[i]);
            }
            __syncthreads();

            // 2. Force evaluation at new positions
            compute_blended_forces(n, n_tiles, b_rigid, eff_side, 0.5f * s_L, k_pair, k_wall, sx, sy, sc, ss, fx, fy, ft, l_ov, l_wv, l_bad);

            // 3. Bitzek et al. (2006) FIRE step adaptation (when zero-temp)
            if (!use_langevin) {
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
                            s_dt = fminf(s_dt * 1.1f, 0.04f);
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
                    for (int m = 0; m < n_tiles; ++m) {
                        vx[m] = vy[m] = vt[m] = 0.0f;
                    }
                } else if (fn2 > 1e-18f && vn2 > 1e-18f) {
                    float c1 = 1.0f - alpha;
                    float c2 = alpha * sqrtf(vn2 / fn2);
                    for (int m = 0; m < n_tiles; ++m) {
                        vx[m] = c1 * vx[m] + c2 * fx[m];
                        vy[m] = c1 * vy[m] + c2 * fy[m];
                        vt[m] = c1 * vt[m] + c2 * ft[m];
                    }
                }
            }

            // Periodic feasibility check & gentle L shrink during exact stage
            if (exact_stage && ((it & 63) == 63 || it + 1 == steps_per_stage)) {
                float max_ov = block_reduce_max(fmaxf(l_ov, l_wv), red);
                float bad_s = block_reduce_sum((float)l_bad, red);
                if (tid == 0) {
                    s_save_best = 0;
                    if (bad_s > 0.5f) {
                        s_bad = 1;
                    } else {
                        if (max_ov < s_best_ov && (s_L <= s_best_L + 1e-5f || s_best_ov > 8e-5f)) {
                            if (max_ov < 8e-5f || s_best_ov >= 8e-5f) {
                                s_best_ov = max_ov;
                                s_best_L = s_L;
                                s_save_best = 1;
                            }
                        }
                        if (max_ov < 8e-5f && s_L < s_best_L) {
                            s_best_L = s_L;
                            s_best_ov = max_ov;
                            s_save_best = 1;
                        }
                        // Gentle squeeze when feasible (larger step if far above L_min)!
                        if (max_ov < 8e-5f && s_L > L_min + 1e-5f) {
                            float step_l = (s_L - L_min > 0.02f) ? 0.0040f : 0.0012f;
                            s_L = fmaxf(L_min, s_L - step_l);
                        }
                    }
                }
                __syncthreads();
                if (s_bad) break;
                if (s_save_best) {
                    for (int m = 0; m < n_tiles; ++m) {
                        int i = tid + m * BLOCK_SIZE;
                        if (i < n) {
                            bx[m] = sx[i]; by[m] = sy[i]; bt[m] = st[i];
                        }
                    }
                }
            }
        }
        if (s_bad) break;
    }

    for (int m = 0; m < n_tiles; ++m) {
        int i = tid + m * BLOCK_SIZE;
        if (i < n) {
            d_ox[base + i] = bx[m];
            d_oy[base + i] = by[m];
            d_ot[base + i] = bt[m];
        }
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

    int32_t batch_size = 0, n = 0, total_steps = 0, num_stages = 0;
    float b_start = 0.0f, temp_init = 0.02f, eff_side = 1.00012f;
    uint32_t base_seed = 0u;
    if (fread(&batch_size, 4, 1, fin) != 1 ||
        fread(&n, 4, 1, fin) != 1 ||
        fread(&total_steps, 4, 1, fin) != 1 ||
        fread(&num_stages, 4, 1, fin) != 1 ||
        fread(&b_start, 4, 1, fin) != 1 ||
        fread(&temp_init, 4, 1, fin) != 1 ||
        fread(&eff_side, 4, 1, fin) != 1 ||
        fread(&base_seed, 4, 1, fin) != 1) {
        fprintf(stderr, "Bad seeds.bin header\n");
        return 1;
    }
    if (batch_size <= 0 || n <= 0 || n > MAX_N || total_steps <= 0 || num_stages <= 0) {
        fprintf(stderr, "Invalid dims: batch=%d n=%d steps=%d stages=%d\n", batch_size, n, total_steps, num_stages);
        return 1;
    }

    size_t total_sq = (size_t)batch_size * (size_t)n;
    std::vector<float> h_Li(batch_size), h_Lm(batch_size);
    std::vector<float> h_x(total_sq), h_y(total_sq), h_t(total_sq);
    for (int b = 0; b < batch_size; ++b) {
        size_t off = (size_t)b * n;
        if (fread(&h_Li[b], 4, 1, fin) != 1 ||
            fread(&h_Lm[b], 4, 1, fin) != 1 ||
            fread(h_x.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_y.data() + off, 4, n, fin) != (size_t)n ||
            fread(h_t.data() + off, 4, n, fin) != (size_t)n) {
            fprintf(stderr, "Short read at item %d\n", b);
            return 1;
        }
    }
    fclose(fin);

    float *d_Li, *d_Lm, *d_x, *d_y, *d_t, *d_oL, *d_oov, *d_ox, *d_oy, *d_ot;
    check_cuda(cudaMalloc(&d_Li, batch_size * 4), "malloc Li");
    check_cuda(cudaMalloc(&d_Lm, batch_size * 4), "malloc Lm");
    check_cuda(cudaMalloc(&d_x, total_sq * 4), "malloc x");
    check_cuda(cudaMalloc(&d_y, total_sq * 4), "malloc y");
    check_cuda(cudaMalloc(&d_t, total_sq * 4), "malloc t");
    check_cuda(cudaMalloc(&d_oL, batch_size * 4), "malloc oL");
    check_cuda(cudaMalloc(&d_oov, batch_size * 4), "malloc oov");
    check_cuda(cudaMalloc(&d_ox, total_sq * 4), "malloc ox");
    check_cuda(cudaMalloc(&d_oy, total_sq * 4), "malloc oy");
    check_cuda(cudaMalloc(&d_ot, total_sq * 4), "malloc ot");

    check_cuda(cudaMemcpy(d_Li, h_Li.data(), batch_size * 4, cudaMemcpyHostToDevice), "cpy Li");
    check_cuda(cudaMemcpy(d_Lm, h_Lm.data(), batch_size * 4, cudaMemcpyHostToDevice), "cpy Lm");
    check_cuda(cudaMemcpy(d_x, h_x.data(), total_sq * 4, cudaMemcpyHostToDevice), "cpy x");
    check_cuda(cudaMemcpy(d_y, h_y.data(), total_sq * 4, cudaMemcpyHostToDevice), "cpy y");
    check_cuda(cudaMemcpy(d_t, h_t.data(), total_sq * 4, cudaMemcpyHostToDevice), "cpy t");

    auto t0 = std::chrono::steady_clock::now();
    soft_rigid_kernel<<<batch_size, BLOCK_SIZE>>>(
        batch_size, n, total_steps, num_stages, b_start, temp_init, eff_side, base_seed,
        d_Li, d_Lm, d_x, d_y, d_t, d_oL, d_oov, d_ox, d_oy, d_ot
    );
    check_cuda(cudaGetLastError(), "kernel launch");
    check_cuda(cudaDeviceSynchronize(), "kernel sync");
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::vector<float> h_oL(batch_size), h_oov(batch_size);
    std::vector<float> h_ox(total_sq), h_oy(total_sq), h_ot(total_sq);
    check_cuda(cudaMemcpy(h_oL.data(), d_oL, batch_size * 4, cudaMemcpyDeviceToHost), "cpy oL");
    check_cuda(cudaMemcpy(h_oov.data(), d_oov, batch_size * 4, cudaMemcpyDeviceToHost), "cpy oov");
    check_cuda(cudaMemcpy(h_ox.data(), d_ox, total_sq * 4, cudaMemcpyDeviceToHost), "cpy ox");
    check_cuda(cudaMemcpy(h_oy.data(), d_oy, total_sq * 4, cudaMemcpyDeviceToHost), "cpy oy");
    check_cuda(cudaMemcpy(h_ot.data(), d_ot, total_sq * 4, cudaMemcpyDeviceToHost), "cpy ot");

    int feas = 0, near = 0, bad = 0;
    float best_L = 1e30f, min_ov = 1e30f;
    for (int b = 0; b < batch_size; ++b) {
        if (!std::isfinite(h_oL[b]) || !std::isfinite(h_oov[b]) || h_oov[b] > 1e8f) {
            bad++;
            continue;
        }
        if (h_oov[b] < min_ov) min_ov = h_oov[b];
        if (h_oov[b] < 1e-4f) {
            feas++;
            if (h_oL[b] < best_L) best_L = h_oL[b];
        }
        if (h_oov[b] < 0.02f) near++;
    }
    printf(
        "SOFTRIGID GPU=%s n=%d batch=%d b0=%.2f T=%.3f steps=%d stages=%d dt=%.3fs (%.1f seeds/s) feas(<1e-4)=%d near(<0.02)=%d bad=%d min_ov=%.6f best_L=%.6f\n",
        prop.name, n, batch_size, b_start, temp_init, total_steps, num_stages, dt,
        batch_size / std::max(dt, 1e-6), feas, near, bad, min_ov, (feas > 0) ? best_L : -1.0f
    );

    FILE* fout = fopen(argv[2], "wb");
    if (!fout) { perror("open out.bin"); return 1; }
    for (int b = 0; b < batch_size; ++b) {
        size_t off = (size_t)b * n;
        fwrite(&h_oL[b], 4, 1, fout);
        fwrite(&h_oov[b], 4, 1, fout);
        fwrite(h_ox.data() + off, 4, n, fout);
        fwrite(h_oy.data() + off, 4, n, fout);
        fwrite(h_ot.data() + off, 4, n, fout);
    }
    fclose(fout);

    cudaFree(d_Li); cudaFree(d_Lm); cudaFree(d_x); cudaFree(d_y); cudaFree(d_t);
    cudaFree(d_oL); cudaFree(d_oov); cudaFree(d_ox); cudaFree(d_oy); cudaFree(d_ot);
    return 0;
}
