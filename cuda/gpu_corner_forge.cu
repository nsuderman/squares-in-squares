// Cycle 35 Option 1: Blackwell sm_120 RTX 5060 Ti (GPU 0 ONLY!) Small-Box
// Corner-Junction Synthesizer.
//
// Targets the 55-125 square top-right L-pocket C(c1, c2, f) bounded by:
//   - Top wall y = H, Right wall x = W
//   - Upright core exclusion [0, core_x] x [0, core_y]
//   - Frozen exact unit-square obstacles (incoming arm flush stacks + core border)
//
// Uses 4-stage Minkowski-rounded -> exact hard-square SAT continuation with
// FIRE damped momentum and 4 diverse seed families across 512 replicas/batch.
//
// Input binary (little-endian):
//   int32 n_tot, int32 n_free, int32 n_out, float32 W, float32 H,
//   float32 core_x, float32 core_y, float32 t_tan, float32 t_cut,
//   float32 r_tan, float32 r_cut, int32 steps, uint32 seed
//   followed by n_tot * (float32 x, float32 y, float32 angle_rad, int32 is_fixed)
// Output binary (little-endian):
//   int32 n_free, int32 kept
//   followed by kept * (float32 max_ov, float32 sum_ov2, int32 seed_fam,
//                       n_free * (float32 x, float32 y, float32 angle_rad))

#include <cuda_runtime.h>
#include <cmath>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>

#define MAX_TOT 256
#define REPS 512
#define THREADS 128
#define PI_HALF 1.5707963267948966f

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
    return rand_u01(s) * 2.0f - 1.0f;
}

__device__ __forceinline__ float sgn_f(float x) {
    return (x >= 0.0f) ? 1.0f : -1.0f;
}

// Smooth SAT overlap force between two Minkowski-rounded squares of core half-side h_eff = 0.5 - r_round.
// At r_round = 0, this is the exact unit-square SAT penetration depth and analytical gradient/torque.
__device__ __forceinline__ void pair_sat_force(
    float xi, float yi, float ti,
    float xj, float yj, float tj,
    float h_eff, float r_round, float stiffness,
    float &fxi, float &fyi, float &tau_i,
    float &ov_out
) {
    float dx = xj - xi;
    float dy = yj - yi;
    if (dx * dx + dy * dy > 2.05f) {
        fxi = fyi = tau_i = ov_out = 0.0f;
        return;
    }
    float ci, si, cj, sj;
    __sincosf(ti, &si, &ci);
    __sincosf(tj, &sj, &cj);

    float best_sep = -1e9f;
    float bdx = 0.0f, bdy = 0.0f, bti = 0.0f;

    #pragma unroll
    for (int owner = 0; owner < 2; ++owner) {
        float co = owner == 0 ? ci : cj;
        float so = owner == 0 ? si : sj;
        float ct = owner == 0 ? cj : ci;
        float st = owner == 0 ? sj : si;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float ax = (k == 0) ? co : -so;
            float ay = (k == 0) ? so :  co;
            float d_proj = dx * ax + dy * ay;
            float sp = sgn_f(d_proj);
            // proj of other square axes onto (ax, ay)
            float ca = ct * ax + st * ay;
            float sa = -st * ax + ct * ay;
            float r_other = h_eff * (fabsf(ca) + fabsf(sa));
            float sep = fabsf(d_proj) - (h_eff + r_other + 2.0f * r_round);
            if (sep >= 0.0f) {
                fxi = fyi = tau_i = ov_out = 0.0f;
                return;
            }
            if (sep > best_sep) {
                best_sep = sep;
                // Gradient of penetration = -sep wrt (xi, yi, ti):
                // d(pen)/d(dx) = -sp * ax  =>  d(pen)/d(xi) = +sp * ax
                float gdx = sp * ax;
                float gdy = sp * ay;
                float ga = h_eff * (-sgn_f(ca) * sa + sgn_f(sa) * ca);
                float dphi = ga - sp * (-dx * ay + dy * ax);
                bdx = gdx;
                bdy = gdy;
                bti = (owner == 0) ? dphi : -ga;
            }
        }
    }

    float pen = -best_sep;
    ov_out = pen;
    // Force = -d/dq (0.5 * k * pen^2) = -k * pen * d(pen)/dq
    float mag = -stiffness * pen;
    fxi = mag * bdx;
    fyi = mag * bdy;
    tau_i = mag * bti * 0.90f;
}

// Wall [0, W] x [0, H] + upright-core exclusion [0, core_x] x [0, core_y]
// + exact slanted arm-cut half-planes keeping free squares strictly out of both incoming arms.
__device__ __forceinline__ void boundary_force(
    float x, float y, float t,
    float W, float H, float core_x, float core_y,
    float t_tan, float t_cut, float r_tan, float r_cut,
    float h_eff, float r_round, float stiffness,
    float &fx, float &fy, float &tau, float &ov_out
) {
    fx = fy = tau = ov_out = 0.0f;
    float c, s;
    __sincosf(t, &s, &c);
    float ac = fabsf(c), as = fabsf(s);
    float extent = h_eff * (ac + as) + r_round;
    // d(extent)/d(t)
    float d_ext = h_eff * (-sgn_f(c) * s + sgn_f(s) * c);

    // 4 outer container walls
    float pen_l = extent - x;
    if (pen_l > 0.0f) { fx += stiffness * pen_l; tau -= stiffness * pen_l * d_ext * 0.5f; ov_out = fmaxf(ov_out, pen_l); }
    float pen_r = (x + extent) - W;
    if (pen_r > 0.0f) { fx -= stiffness * pen_r; tau -= stiffness * pen_r * d_ext * 0.5f; ov_out = fmaxf(ov_out, pen_r); }
    float pen_b = extent - y;
    if (pen_b > 0.0f) { fy += stiffness * pen_b; tau -= stiffness * pen_b * d_ext * 0.5f; ov_out = fmaxf(ov_out, pen_b); }
    float pen_t = (y + extent) - H;
    if (pen_t > 0.0f) { fy -= stiffness * pen_t; tau -= stiffness * pen_t * d_ext * 0.5f; ov_out = fmaxf(ov_out, pen_t); }

    // Upright core exclusion rectangle [0, core_x] x [0, core_y]
    if (core_x > 0.0f && core_y > 0.0f) {
        if (x - extent < core_x && y - extent < core_y) {
            float pen_cx = core_x - (x - extent);
            float pen_cy = core_y - (y - extent);
            if (pen_cx > 0.0f && pen_cy > 0.0f) {
                if (pen_cx < pen_cy) {
                    fx += stiffness * pen_cx;
                    tau -= stiffness * pen_cx * d_ext * 0.45f;
                    ov_out = fmaxf(ov_out, pen_cx);
                } else {
                    fy += stiffness * pen_cy;
                    tau -= stiffness * pen_cy * d_ext * 0.45f;
                    ov_out = fmaxf(ov_out, pen_cy);
                }
            }
        }
    }

    // Watertight back-wall planes behind the two frozen guard stacks:
    // Top arm continuation: require x + y * t_tan >= t_cut
    if (t_cut > -1e8f && y > core_y - 0.5f) {
        float inv_n = rsqrtf(1.0f + t_tan * t_tan);
        float nx = inv_n, ny = t_tan * inv_n;
        float ext_n = h_eff * (fabsf(c * nx + s * ny) + fabsf(-s * nx + c * ny)) + r_round;
        float pen_ta = (t_cut * inv_n) - (x * nx + y * ny - ext_n);
        if (pen_ta > 0.0f) {
            float d_ext_n = h_eff * (sgn_f(c * nx + s * ny) * (-s * nx + c * ny) + sgn_f(-s * nx + c * ny) * (-c * nx - s * ny));
            fx += stiffness * pen_ta * nx;
            fy += stiffness * pen_ta * ny;
            tau -= stiffness * pen_ta * d_ext_n * 0.7f;
            ov_out = fmaxf(ov_out, pen_ta);
        }
    }
    // Right arm continuation: require y - x * r_tan >= r_cut
    if (r_cut > -1e8f && x > core_x - 0.5f) {
        float inv_n = rsqrtf(1.0f + r_tan * r_tan);
        float nx = -r_tan * inv_n, ny = inv_n;
        float ext_n = h_eff * (fabsf(c * nx + s * ny) + fabsf(-s * nx + c * ny)) + r_round;
        float pen_ra = (r_cut * inv_n) - (x * nx + y * ny - ext_n);
        if (pen_ra > 0.0f) {
            float d_ext_n = h_eff * (sgn_f(c * nx + s * ny) * (-s * nx + c * ny) + sgn_f(-s * nx + c * ny) * (-c * nx - s * ny));
            fx += stiffness * pen_ra * nx;
            fy += stiffness * pen_ra * ny;
            tau -= stiffness * pen_ra * d_ext_n * 0.7f;
            ov_out = fmaxf(ov_out, pen_ra);
        }
    }
}

__device__ __forceinline__ float exact_pair_ov(
    float xi, float yi, float ti, float xj, float yj, float tj
) {
    float dx = xj - xi;
    float dy = yj - yi;
    if (dx * dx + dy * dy > 2.02f) return 0.0f;
    float ci, si, cj, sj;
    __sincosf(ti, &si, &ci);
    __sincosf(tj, &sj, &cj);
    float best_sep = -1e9f;
    #pragma unroll
    for (int owner = 0; owner < 2; ++owner) {
        float co = owner == 0 ? ci : cj;
        float so = owner == 0 ? si : sj;
        float ct = owner == 0 ? cj : ci;
        float st = owner == 0 ? sj : si;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float ax = (k == 0) ? co : -so;
            float ay = (k == 0) ? so :  co;
            float d_proj = fabsf(dx * ax + dy * ay);
            float r_other = 0.5f * (fabsf(ct * ax + st * ay) + fabsf(-st * ax + ct * ay));
            float sep = d_proj - (0.5f + r_other);
            if (sep >= 0.0f) return 0.0f;
            if (sep > best_sep) best_sep = sep;
        }
    }
    return -best_sep;
}

__global__ void corner_forge_kernel(
    int n_tot,
    int n_free,
    float W,
    float H,
    float core_x,
    float core_y,
    float t_tan,
    float t_cut,
    float r_tan,
    float r_cut,
    int steps,
    uint32_t base_seed,
    const float *__restrict__ in_x,
    const float *__restrict__ in_y,
    const float *__restrict__ in_a,
    float *__restrict__ out_x,
    float *__restrict__ out_y,
    float *__restrict__ out_a,
    float *__restrict__ out_maxov,
    float *__restrict__ out_sumov2,
    int *__restrict__ out_fam
) {
    int rep = blockIdx.x;
    int tid = threadIdx.x;
    int fam = rep & 3;

    __shared__ float sx[MAX_TOT];
    __shared__ float sy[MAX_TOT];
    __shared__ float sa[MAX_TOT];
    __shared__ float vx[MAX_TOT];
    __shared__ float vy[MAX_TOT];
    __shared__ float va[MAX_TOT];
    __shared__ float red_max[THREADS];
    __shared__ float red_sum[THREADS];
    __shared__ float sh_p;

    uint32_t rng = base_seed ^ (rep * 2654435761u) ^ (tid * 2246822519u) ^ 0x9e3779b9u;
    xorshift32(rng);

    // Initialize fixed obstacles
    for (int i = n_free + tid; i < n_tot; i += THREADS) {
        sx[i] = in_x[i];
        sy[i] = in_y[i];
        sa[i] = in_a[i];
        vx[i] = vy[i] = va[i] = 0.0f;
    }

    // Initialize free squares using 4 diverse seed families strictly inside the watertight L-pocket
    for (int i = tid; i < n_free; i += THREADS) {
        vx[i] = vy[i] = va[i] = 0.0f;
        if (fam == 3) {
            // Store-corner melted perturbation
            float x = in_x[i] + 0.35f * rand_sym(rng);
            float y = in_y[i] + 0.35f * rand_sym(rng);
            float a = in_a[i] + 0.30f * rand_sym(rng);
            sx[i] = fminf(fmaxf(x, 0.45f), W - 0.45f);
            sy[i] = fminf(fmaxf(y, 0.45f), H - 0.45f);
            sa[i] = a;
        } else if (fam == 1) {
            // Chevron / diagonal tilted grid in the watertight L-pocket
            float px = W - 1.0f, py = H - 1.0f;
            for (int tr = 0; tr < 32; ++tr) {
                float cx = 0.5f + rand_u01(rng) * (W - 1.0f);
                float cy = 0.5f + rand_u01(rng) * (H - 1.0f);
                if ((cx > core_x + 0.1f || cy > core_y + 0.1f) &&
                    (cy <= core_y - 0.2f || cx + cy * t_tan >= t_cut + 0.3f) &&
                    (cx <= core_x - 0.2f || cy - cx * r_tan >= r_cut + 0.3f)) {
                    px = cx; py = cy; break;
                }
            }
            float base_deg = (rand_u01(rng) < 0.5f) ? 24.0f : 45.0f;
            if (rep & 4) base_deg = -base_deg;
            sx[i] = px;
            sy[i] = py;
            sa[i] = (base_deg + 8.0f * rand_sym(rng)) * 0.0174532925f;
        } else if (fam == 2) {
            // Mitered upright corner + tilted seam buffer
            float px = W - 1.0f, py = H - 1.0f;
            for (int tr = 0; tr < 32; ++tr) {
                float cx = 0.5f + rand_u01(rng) * (W - 1.0f);
                float cy = 0.5f + rand_u01(rng) * (H - 1.0f);
                if ((cx > core_x + 0.1f || cy > core_y + 0.1f) &&
                    (cy <= core_y - 0.2f || cx + cy * t_tan >= t_cut + 0.3f) &&
                    (cx <= core_x - 0.2f || cy - cx * r_tan >= r_cut + 0.3f)) {
                    px = cx; py = cy; break;
                }
            }
            float is_outer = (px > core_x + 0.3f && py > core_y + 0.3f) ? 1.0f : 0.0f;
            sx[i] = px;
            sy[i] = py;
            sa[i] = is_outer > 0.5f ? (0.08f * rand_sym(rng)) : (0.45f * rand_u01(rng));
        } else {
            // From-scratch random disk-to-square strictly in the watertight L-pocket
            float px = W - 1.0f, py = H - 1.0f;
            for (int tr = 0; tr < 32; ++tr) {
                float cx = 0.5f + rand_u01(rng) * (W - 1.0f);
                float cy = 0.5f + rand_u01(rng) * (H - 1.0f);
                if ((cx > core_x + 0.1f || cy > core_y + 0.1f) &&
                    (cy <= core_y - 0.2f || cx + cy * t_tan >= t_cut + 0.3f) &&
                    (cx <= core_x - 0.2f || cy - cx * r_tan >= r_cut + 0.3f)) {
                    px = cx; py = cy; break;
                }
            }
            sx[i] = px;
            sy[i] = py;
            sa[i] = rand_u01(rng) * PI_HALF;
        }
    }
    __syncthreads();

    // 4-stage soft-to-rigid FIRE damped momentum continuation
    for (int st = 0; st < steps; ++st) {
        float u = (float)st / (float)steps;
        float r_round, stiff, noise_t, noise_a, beta, dt_step, vcap;
        if (u < 0.25f) {
            float v = u / 0.25f;
            r_round = 0.42f * (1.0f - v) + 0.16f * v;
            stiff = 6.0f + 16.0f * v;
            noise_t = 0.028f * (1.0f - 0.7f * v);
            noise_a = 0.042f * (1.0f - 0.7f * v);
            beta = 0.72f;
            dt_step = 0.024f;
            vcap = 0.06f;
        } else if (u < 0.55f) {
            float v = (u - 0.25f) / 0.30f;
            r_round = 0.16f * (1.0f - v) + 0.03f * v;
            stiff = 22.0f + 68.0f * v;
            noise_t = 0.008f * (1.0f - v);
            noise_a = 0.012f * (1.0f - v);
            beta = 0.84f;
            dt_step = 0.014f;
            vcap = 0.04f;
        } else if (u < 0.75f) {
            float v = (u - 0.55f) / 0.20f;
            r_round = 0.03f * (1.0f - v);
            stiff = 90.0f + 160.0f * v;
            noise_t = 0.0f;
            noise_a = 0.0f;
            beta = 0.86f;
            dt_step = 0.005f;
            vcap = 0.018f;
        } else {
            // Pure exact hard-square SAT polish (high stiffness, small step -> tight convergence)
            r_round = 0.0f;
            stiff = 600.0f;
            noise_t = 0.0f;
            noise_a = 0.0f;
            beta = 0.88f;
            dt_step = 0.0018f;
            vcap = 0.006f;
        }
        float h_eff = 0.5f - r_round;

        float local_p = 0.0f;
        for (int i = tid; i < n_free; i += THREADS) {
            float xi = sx[i], yi = sy[i], ti = sa[i];
            float fx, fy, tau, ovb;
            boundary_force(xi, yi, ti, W, H, core_x, core_y, t_tan, t_cut, r_tan, r_cut, h_eff, r_round, stiff * 1.4f, fx, fy, tau, ovb);
            for (int j = 0; j < n_tot; ++j) {
                if (j == i) continue;
                float pfx, pfy, ptau, pov;
                pair_sat_force(xi, yi, ti, sx[j], sy[j], sa[j], h_eff, r_round, stiff, pfx, pfy, ptau, pov);
                fx += pfx;
                fy += pfy;
                tau += ptau;
            }
            float nxi = vx[i] * beta + dt_step * fx;
            float nyi = vy[i] * beta + dt_step * fy;
            float nai = va[i] * beta + dt_step * tau * 1.6f;
            // Light FIRE power check
            local_p += nxi * fx + nyi * fy + nai * tau;
            nxi = fminf(fmaxf(nxi, -vcap), vcap);
            nyi = fminf(fmaxf(nyi, -vcap), vcap);
            nai = fminf(fmaxf(nai, -vcap * 1.4f), vcap * 1.4f);
            vx[i] = nxi;
            vy[i] = nyi;
            va[i] = nai;
        }
        // Global FIRE velocity damping if moving uphill
        red_sum[tid] = local_p;
        __syncthreads();
        for (int s = THREADS / 2; s > 0; s >>= 1) {
            if (tid < s) red_sum[tid] += red_sum[tid + s];
            __syncthreads();
        }
        if (tid == 0) sh_p = red_sum[0];
        __syncthreads();
        float damp = (sh_p < 0.0f) ? 0.45f : 1.0f;

        for (int i = tid; i < n_free; i += THREADS) {
            vx[i] *= damp;
            vy[i] *= damp;
            va[i] *= damp;
            sx[i] += vx[i] + (noise_t > 0.0f ? noise_t * rand_sym(rng) : 0.0f);
            sy[i] += vy[i] + (noise_t > 0.0f ? noise_t * rand_sym(rng) : 0.0f);
            sa[i] += va[i] + (noise_a > 0.0f ? noise_a * rand_sym(rng) : 0.0f);
            // Keep strictly near container bounds
            sx[i] = fminf(fmaxf(sx[i], 0.35f), W - 0.35f);
            sy[i] = fminf(fmaxf(sy[i], 0.35f), H - 0.35f);
        }
        __syncthreads();
    }

    // Exact hard-square (r = 0) final overlap evaluation
    float my_max = 0.0f;
    float my_sum2 = 0.0f;
    for (int i = tid; i < n_free; i += THREADS) {
        float xi = sx[i], yi = sy[i], ti = sa[i];
        float fx, fy, tau, ovb;
        boundary_force(xi, yi, ti, W, H, core_x, core_y, t_tan, t_cut, r_tan, r_cut, 0.5f, 0.0f, 1.0f, fx, fy, tau, ovb);
        if (ovb > my_max) my_max = ovb;
        my_sum2 += ovb * ovb;
        for (int j = 0; j < n_tot; ++j) {
            if (j == i) continue;
            float ov = exact_pair_ov(xi, yi, ti, sx[j], sy[j], sa[j]);
            if (ov > 0.0f) {
                if (ov > my_max) my_max = ov;
                float w = (j > i) ? 1.0f : 0.0f;
                my_sum2 += (j >= n_free ? 1.0f : w) * ov * ov;
            }
        }
    }
    red_max[tid] = my_max;
    red_sum[tid] = my_sum2;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            red_max[tid] = fmaxf(red_max[tid], red_max[tid + s]);
            red_sum[tid] += red_sum[tid + s];
        }
        __syncthreads();
    }

    int base = rep * n_free;
    for (int i = tid; i < n_free; i += THREADS) {
        out_x[base + i] = sx[i];
        out_y[base + i] = sy[i];
        out_a[base + i] = sa[i];
    }
    if (tid == 0) {
        out_maxov[rep] = red_max[0];
        out_sumov2[rep] = red_sum[0];
        out_fam[rep] = fam;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <input.bin> <output.bin>\n", argv[0]);
        return 2;
    }
    // MANDATORY GPU 0 SAFETY GUARD: ONLY RTX 5060 Ti, NEVER touch GPU 1 (RTX 3060).
    cudaDeviceProp prop;
    cudaError_t err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess || strstr(prop.name, "5060") == NULL) {
        fprintf(stderr, "ABORT: GPU 0 is '%s', expected RTX 5060!\n", err == cudaSuccess ? prop.name : "ERROR");
        return 3;
    }
    cudaSetDevice(0);

    FILE *fin = fopen(argv[1], "rb");
    if (!fin) { perror("open input"); return 4; }
    int32_t n_tot = 0, n_free = 0, n_out = 24, steps = 5000;
    float W = 0.0f, H = 0.0f, core_x = 0.0f, core_y = 0.0f;
    float t_tan = 0.0f, t_cut = -1e9f, r_tan = 0.0f, r_cut = -1e9f;
    uint32_t seed = 1;
    if (fread(&n_tot, 4, 1, fin) != 1 || fread(&n_free, 4, 1, fin) != 1 ||
        fread(&n_out, 4, 1, fin) != 1 || fread(&W, 4, 1, fin) != 1 ||
        fread(&H, 4, 1, fin) != 1 || fread(&core_x, 4, 1, fin) != 1 ||
        fread(&core_y, 4, 1, fin) != 1 || fread(&t_tan, 4, 1, fin) != 1 ||
        fread(&t_cut, 4, 1, fin) != 1 || fread(&r_tan, 4, 1, fin) != 1 ||
        fread(&r_cut, 4, 1, fin) != 1 || fread(&steps, 4, 1, fin) != 1 ||
        fread(&seed, 4, 1, fin) != 1) {
        fprintf(stderr, "Bad input header\n"); fclose(fin); return 5;
    }
    if (n_tot <= 0 || n_tot > MAX_TOT || n_free <= 0 || n_free > n_tot) {
        fprintf(stderr, "Invalid n_tot=%d n_free=%d (max=%d)\n", n_tot, n_free, MAX_TOT);
        fclose(fin); return 6;
    }
    if (n_out > REPS) n_out = REPS;

    float *h_ix = (float *)malloc(n_tot * 4);
    float *h_iy = (float *)malloc(n_tot * 4);
    float *h_ia = (float *)malloc(n_tot * 4);
    for (int i = 0; i < n_tot; ++i) {
        float xyaf[4];
        if (fread(xyaf, 4, 4, fin) != 4) { fprintf(stderr, "Short input body\n"); return 7; }
        h_ix[i] = xyaf[0]; h_iy[i] = xyaf[1]; h_ia[i] = xyaf[2];
    }
    fclose(fin);

    float *d_ix, *d_iy, *d_ia, *d_ox, *d_oy, *d_oa, *d_mo, *d_s2;
    int *d_fam;
    size_t tot = (size_t)REPS * (size_t)n_free;
    cudaMalloc(&d_ix, n_tot * 4); cudaMalloc(&d_iy, n_tot * 4); cudaMalloc(&d_ia, n_tot * 4);
    cudaMalloc(&d_ox, tot * 4); cudaMalloc(&d_oy, tot * 4); cudaMalloc(&d_oa, tot * 4);
    cudaMalloc(&d_mo, REPS * 4); cudaMalloc(&d_s2, REPS * 4); cudaMalloc(&d_fam, REPS * 4);

    cudaMemcpy(d_ix, h_ix, n_tot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_iy, h_iy, n_tot * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ia, h_ia, n_tot * 4, cudaMemcpyHostToDevice);

    auto t0 = std::chrono::steady_clock::now();
    corner_forge_kernel<<<REPS, THREADS>>>(
        n_tot, n_free, W, H, core_x, core_y, t_tan, t_cut, r_tan, r_cut, steps, seed,
        d_ix, d_iy, d_ia, d_ox, d_oy, d_oa, d_mo, d_s2, d_fam
    );
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 8;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    float *h_ox = (float *)malloc(tot * 4);
    float *h_oy = (float *)malloc(tot * 4);
    float *h_oa = (float *)malloc(tot * 4);
    float *h_mo = (float *)malloc(REPS * 4);
    float *h_s2 = (float *)malloc(REPS * 4);
    int *h_fam = (int *)malloc(REPS * 4);
    cudaMemcpy(h_ox, d_ox, tot * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_oy, d_oy, tot * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_oa, d_oa, tot * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_mo, d_mo, REPS * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_s2, d_s2, REPS * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fam, d_fam, REPS * 4, cudaMemcpyDeviceToHost);

    int order[REPS];
    int near_cnt = 0;
    float fam_best[4] = {1e9f, 1e9f, 1e9f, 1e9f};
    for (int i = 0; i < REPS; ++i) {
        order[i] = i;
        if (h_mo[i] < 0.03f) ++near_cnt;
        int f = h_fam[i] & 3;
        if (h_mo[i] < fam_best[f]) fam_best[f] = h_mo[i];
    }
    for (int i = 0; i < n_out; ++i) {
        int bi = i;
        for (int j = i + 1; j < REPS; ++j) {
            int a = order[j], b = order[bi];
            if (h_mo[a] < h_mo[b] || (h_mo[a] == h_mo[b] && h_s2[a] < h_s2[b])) bi = j;
        }
        int tmp = order[i]; order[i] = order[bi]; order[bi] = tmp;
    }

    FILE *fout = fopen(argv[2], "wb");
    if (!fout) { perror("open output"); return 9; }
    fwrite(&n_free, 4, 1, fout);
    fwrite(&n_out, 4, 1, fout);
    for (int k = 0; k < n_out; ++k) {
        int r = order[k];
        fwrite(&h_mo[r], 4, 1, fout);
        fwrite(&h_s2[r], 4, 1, fout);
        fwrite(&h_fam[r], 4, 1, fout);
        int base = r * n_free;
        for (int i = 0; i < n_free; ++i) {
            float buf[3] = {h_ox[base + i], h_oy[base + i], h_oa[base + i]};
            fwrite(buf, 4, 3, fout);
        }
    }
    fclose(fout);

    printf("{\"gpu\":\"%s\",\"reps\":%d,\"n_tot\":%d,\"n_free\":%d,\"min_ov\":%.6f,\"near_cnt\":%d,"
           "\"fam_best\":[%.5f,%.5f,%.5f,%.5f],\"sec\":%.4f,\"reps_per_s\":%.1f}\n",
           prop.name, REPS, n_tot, n_free, h_mo[order[0]], near_cnt,
           fam_best[0], fam_best[1], fam_best[2], fam_best[3],
           sec, sec > 0 ? REPS / sec : 0.0);

    free(h_ix); free(h_iy); free(h_ia);
    free(h_ox); free(h_oy); free(h_oa); free(h_mo); free(h_s2); free(h_fam);
    cudaFree(d_ix); cudaFree(d_iy); cudaFree(d_ia);
    cudaFree(d_ox); cudaFree(d_oy); cudaFree(d_oa);
    cudaFree(d_mo); cudaFree(d_s2); cudaFree(d_fam);
    return 0;
}
