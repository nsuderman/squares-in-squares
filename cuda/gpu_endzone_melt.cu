// Cycle 32 Pillar C: Blackwell sm_120 RTX 5060 Ti (GPU 0 ONLY!) 512-replica
// rounded-square end-zone & full-box thick-block Langevin/momentum melter.
//
// Input binary (little-endian):
//   int32 n, int32 n_out, float32 L_init, float32 cx, float32 cy, float32 rad,
//   float32 q4_lam, int32 steps, uint32 seed
//   followed by n * (float32 x, float32 y, float32 angle_rad, float32 is_mobile)
// Output binary (little-endian):
//   int32 n, int32 kept
//   followed by kept * (float32 score, float32 L_final, float32 max_ov,
//                       n * (float32 x, float32 y, float32 angle_rad))

#include <cuda_runtime.h>
#include <cmath>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_N 1024
#define REPS 512
#define THREADS 128

__device__ __forceinline__ uint32_t xorshift32(uint32_t &s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float rand_sym(uint32_t &s) {
    return (float)(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 8388608.0f) - 1.0f;
}

// Fast smooth SAT-like overlap force between two Minkowski-rounded squares of inner half-side h = 0.5 - r
// Approximated by rounded-box signed distance using separating face normal of the dominant axis.
__device__ __forceinline__ void pair_rounded_force(
    float xi, float yi, float ti,
    float xj, float yj, float tj,
    float h_eff, float r_round, float stiffness,
    float &fx, float &fy, float &tau_i, float &ov_out
) {
    float dx = xj - xi;
    float dy = yj - yi;
    if (fabsf(dx) > 1.48f || fabsf(dy) > 1.48f) {
        fx = fy = tau_i = ov_out = 0.0f;
        return;
    }
    float ci = cosf(ti), si = sinf(ti);
    float cj = cosf(tj), sj = sinf(tj);

    // Test 4 separating axes (2 of i, 2 of j); pick max separation (smallest penetration).
    float best_sep = -1e9f;
    float bx = 1.0f, by = 0.0f;
    float sign_ij = 1.0f;
    float best_owner_i = 1.0f;

    float axs[4] = {ci, -si, cj, -sj};
    float ays[4] = {si,  ci, sj,  cj};

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float ax = axs[k], ay = ays[k];
        float d_proj = dx * ax + dy * ay;
        float ri = h_eff * (fabsf(ci * ax + si * ay) + fabsf(-si * ax + ci * ay));
        float rj = h_eff * (fabsf(cj * ax + sj * ay) + fabsf(-sj * ax + cj * ay));
        float sep = fabsf(d_proj) - (ri + rj + 2.0f * r_round);
        if (sep > best_sep) {
            best_sep = sep;
            bx = ax;
            by = ay;
            sign_ij = (d_proj >= 0.0f) ? 1.0f : -1.0f;
            best_owner_i = (k < 2) ? 1.0f : 0.0f;
        }
    }

    if (best_sep >= 0.0f) {
        fx = fy = tau_i = ov_out = 0.0f;
        return;
    }
    float pen = -best_sep;
    ov_out = pen;
    float mag = stiffness * pen;
    // Push i away from j along (-sign_ij * (bx, by))
    fx = -sign_ij * bx * mag;
    fy = -sign_ij * by * mag;

    // Torque on i from contact lever (approximated by closest corner of j vs center i)
    float s_c = (best_owner_i < 0.5f) ? -sign_ij : sign_ij;
    // Contact corner of i along +s_c*(bx,by)
    float px = xi + h_eff * (((ci * bx + si * by) * s_c >= 0.0f ? 1.0f : -1.0f) * ci
                           + ((-si * bx + ci * by) * s_c >= 0.0f ? 1.0f : -1.0f) * (-si));
    float py = yi + h_eff * (((ci * bx + si * by) * s_c >= 0.0f ? 1.0f : -1.0f) * si
                           + ((-si * bx + ci * by) * s_c >= 0.0f ? 1.0f : -1.0f) * ci);
    tau_i = ((px - xi) * fy - (py - yi) * fx) * 0.45f;
}

__global__ void endzone_melt_kernel(
    int n,
    float L_init,
    float q4_lam,
    int steps,
    uint32_t base_seed,
    const float *__restrict__ in_x,
    const float *__restrict__ in_y,
    const float *__restrict__ in_a,
    const float *__restrict__ in_mob,
    float *__restrict__ out_x,
    float *__restrict__ out_y,
    float *__restrict__ out_a,
    float *__restrict__ out_score,
    float *__restrict__ out_L,
    float *__restrict__ out_ov
) {
    int rep = blockIdx.x;
    int tid = threadIdx.x;

    __shared__ float sx[MAX_N];
    __shared__ float sy[MAX_N];
    __shared__ float sa[MAX_N];
    __shared__ float smob[MAX_N];
    __shared__ float vx[MAX_N];
    __shared__ float vy[MAX_N];
    __shared__ float va[MAX_N];
    __shared__ float s_ov_max;

    uint32_t rng = base_seed ^ ((uint32_t)(rep + 1) * 0x9E3779B9u) ^ ((uint32_t)(tid + 17) * 0x85EBCA6Bu);
    float rep_u = (float)rep / (float)REPS;
    float r_start = 0.22f + 0.22f * rep_u;            // Minkowski rounding radius schedule: 0.22..0.44 -> 0
    float l_target = L_init * (0.9990f - 0.0020f * ((rep & 7) / 7.0f));
    float noise_amp = 0.008f + 0.018f * (((rep >> 3) & 7) / 7.0f);
    float q4_local = q4_lam * (0.5f + 1.5f * (((rep >> 6) & 3) / 3.0f));

    for (int i = tid; i < n; i += THREADS) {
        float mob = in_mob[i];
        float jx = mob > 0.0f ? noise_amp * 2.0f * rand_sym(rng) * mob : 0.0f;
        float jy = mob > 0.0f ? noise_amp * 2.0f * rand_sym(rng) * mob : 0.0f;
        float ja = mob > 0.0f ? (0.04f + 0.08f * rep_u) * rand_sym(rng) * mob : 0.0f;
        sx[i] = in_x[i] + jx;
        sy[i] = in_y[i] + jy;
        sa[i] = in_a[i] + ja;
        smob[i] = mob;
        vx[i] = vy[i] = va[i] = 0.0f;
    }
    __syncthreads();

    float L_cur = L_init * 1.015f;
    for (int st = 0; st < steps; ++st) {
        float t = (float)st / (float)(steps - 1);
        float r_round = 0.0f;
        if (t < 0.18f) {
            r_round = r_start * (t / 0.18f);
        } else if (t < 0.78f) {
            float u = (t - 0.18f) / 0.60f;
            r_round = r_start * (1.0f - u);
        } else {
            r_round = 0.0f;
        }
        float h_eff = 0.5f - r_round;

        if (t < 0.25f) {
            float u = t / 0.25f;
            L_cur = L_init * (1.015f * (1.0f - u) + 1.004f * u);
        } else if (t < 0.85f) {
            float u = (t - 0.25f) / 0.60f;
            L_cur = L_init * 1.004f * (1.0f - u) + l_target * u;
        } else {
            L_cur = l_target;
        }

        float stiffness = 0.35f + 0.65f * t;
        float step_lr = 0.10f * (1.0f - 0.75f * t);
        float damp = (t < 0.75f) ? 0.80f : 0.65f;
        float lang = (t < 0.72f) ? noise_amp * (1.0f - t / 0.72f) : 0.0f;
        float q4_now = (t < 0.65f) ? q4_local * (1.0f - t / 0.65f) : 0.0f;

        for (int i = tid; i < n; i += THREADS) {
            float mob = smob[i];
            if (mob <= 0.0f) continue;

            float xi = sx[i], yi = sy[i], ti = sa[i];
            float fx_sum = 0.0f, fy_sum = 0.0f, tau_sum = 0.0f;

            for (int j = 0; j < n; ++j) {
                if (j == i) continue;
                float fx, fy, tau, ov;
                pair_rounded_force(xi, yi, ti, sx[j], sy[j], sa[j], h_eff, r_round, stiffness, fx, fy, tau, ov);
                fx_sum += fx;
                fy_sum += fy;
                tau_sum += tau;
            }

            // Wall containment forces on [0, L_cur]^2
            float ci = fabsf(cosf(ti)), si = fabsf(sinf(ti));
            float ext = h_eff * (ci + si) + r_round;
            float w_stiff = 2.0f * stiffness;
            if (xi - ext < 0.0f) fx_sum += w_stiff * (ext - xi);
            if (xi + ext > L_cur) fx_sum -= w_stiff * (xi + ext - L_cur);
            if (yi - ext < 0.0f) fy_sum += w_stiff * (ext - yi);
            if (yi + ext > L_cur) fy_sum -= w_stiff * (yi + ext - L_cur);

            // Q4 tilt torque (encourages breaking rigid 0/90 grid locks during melt)
            tau_sum += q4_now * sinf(4.0f * ti);

            // Langevin thermal kick
            if (lang > 0.0f) {
                fx_sum += lang * rand_sym(rng);
                fy_sum += lang * rand_sym(rng);
                tau_sum += lang * 0.5f * rand_sym(rng);
            }

            float vxi = damp * vx[i] + step_lr * fx_sum;
            float vyi = damp * vy[i] + step_lr * fy_sum;
            float vai = damp * va[i] + step_lr * 0.6f * tau_sum;
            vxi = fminf(fmaxf(vxi, -0.15f), 0.15f);
            vyi = fminf(fmaxf(vyi, -0.15f), 0.15f);
            vai = fminf(fmaxf(vai, -0.12f), 0.12f);

            vx[i] = vxi;
            vy[i] = vyi;
            va[i] = vai;
        }
        __syncthreads();

        for (int i = tid; i < n; i += THREADS) {
            if (smob[i] <= 0.0f) continue;
            sx[i] += vx[i];
            sy[i] += vy[i];
            sa[i] += va[i];
        }
        __syncthreads();
    }

    // Final exact square max overlap (r_round = 0)
    if (tid == 0) s_ov_max = 0.0f;
    __syncthreads();
    float local_max = 0.0f;
    for (int i = tid; i < n; i += THREADS) {
        float xi = sx[i], yi = sy[i], ti = sa[i];
        for (int j = i + 1; j < n; ++j) {
            float fx, fy, tau, ov;
            pair_rounded_force(xi, yi, ti, sx[j], sy[j], sa[j], 0.5f, 0.0f, 1.0f, fx, fy, tau, ov);
            if (ov > local_max) local_max = ov;
        }
        float ext = 0.5f * (fabsf(cosf(ti)) + fabsf(sinf(ti)));
        local_max = fmaxf(local_max, ext - xi);
        local_max = fmaxf(local_max, xi + ext - L_cur);
        local_max = fmaxf(local_max, ext - yi);
        local_max = fmaxf(local_max, yi + ext - L_cur);
    }
    atomicMax((int *)&s_ov_max, __float_as_int(fmaxf(local_max, 0.0f)));
    __syncthreads();

    int base = rep * n;
    for (int i = tid; i < n; i += THREADS) {
        out_x[base + i] = sx[i];
        out_y[base + i] = sy[i];
        out_a[base + i] = sa[i];
    }
    if (tid == 0) {
        float mov = s_ov_max;
        out_ov[rep] = mov;
        out_L[rep] = L_cur;
        out_score[rep] = L_cur + 5.0f * mov;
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
    int32_t n = 0, n_out = 16, steps = 3500;
    float L_init = 0.0f, cx = 0.0f, cy = 0.0f, rad = 0.0f, q4_lam = 0.0f;
    uint32_t seed = 1;
    if (fread(&n, 4, 1, fin) != 1 || fread(&n_out, 4, 1, fin) != 1 ||
        fread(&L_init, 4, 1, fin) != 1 || fread(&cx, 4, 1, fin) != 1 ||
        fread(&cy, 4, 1, fin) != 1 || fread(&rad, 4, 1, fin) != 1 ||
        fread(&q4_lam, 4, 1, fin) != 1 || fread(&steps, 4, 1, fin) != 1 ||
        fread(&seed, 4, 1, fin) != 1) {
        fprintf(stderr, "Bad input header\n"); fclose(fin); return 5;
    }
    if (n <= 0 || n > MAX_N) {
        fprintf(stderr, "Invalid n=%d\n", n); fclose(fin); return 6;
    }
    if (n_out > REPS) n_out = REPS;

    float *h_in_x = (float *)malloc(n * 4);
    float *h_in_y = (float *)malloc(n * 4);
    float *h_in_a = (float *)malloc(n * 4);
    float *h_in_m = (float *)malloc(n * 4);
    for (int i = 0; i < n; ++i) {
        float buf[4];
        if (fread(buf, 4, 4, fin) != 4) { fprintf(stderr, "Short input body\n"); return 7; }
        h_in_x[i] = buf[0]; h_in_y[i] = buf[1]; h_in_a[i] = buf[2]; h_in_m[i] = buf[3];
    }
    fclose(fin);

    float *d_ix, *d_iy, *d_ia, *d_im, *d_ox, *d_oy, *d_oa, *d_sc, *d_L, *d_ov;
    size_t tot = (size_t)REPS * (size_t)n;
    cudaMalloc(&d_ix, n * 4); cudaMalloc(&d_iy, n * 4);
    cudaMalloc(&d_ia, n * 4); cudaMalloc(&d_im, n * 4);
    cudaMalloc(&d_ox, tot * 4); cudaMalloc(&d_oy, tot * 4); cudaMalloc(&d_oa, tot * 4);
    cudaMalloc(&d_sc, REPS * 4); cudaMalloc(&d_L, REPS * 4); cudaMalloc(&d_ov, REPS * 4);

    cudaMemcpy(d_ix, h_in_x, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_iy, h_in_y, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ia, h_in_a, n * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_im, h_in_m, n * 4, cudaMemcpyHostToDevice);

    endzone_melt_kernel<<<REPS, THREADS>>>(n, L_init, q4_lam, steps, seed, d_ix, d_iy, d_ia, d_im, d_ox, d_oy, d_oa, d_sc, d_L, d_ov);
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 8;
    }

    float *h_ox = (float *)malloc(tot * 4);
    float *h_oy = (float *)malloc(tot * 4);
    float *h_oa = (float *)malloc(tot * 4);
    float *h_sc = (float *)malloc(REPS * 4);
    float *h_L  = (float *)malloc(REPS * 4);
    float *h_ov = (float *)malloc(REPS * 4);
    cudaMemcpy(h_ox, d_ox, tot * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_oy, d_oy, tot * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_oa, d_oa, tot * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_sc, d_sc, REPS * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_L,  d_L,  REPS * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ov, d_ov, REPS * 4, cudaMemcpyDeviceToHost);

    // Simple selection sort of top n_out replicas by score
    int order[REPS];
    for (int i = 0; i < REPS; ++i) order[i] = i;
    for (int i = 0; i < n_out; ++i) {
        int bi = i;
        for (int j = i + 1; j < REPS; ++j) {
            if (h_sc[order[j]] < h_sc[order[bi]]) bi = j;
        }
        int tmp = order[i]; order[i] = order[bi]; order[bi] = tmp;
    }

    FILE *fout = fopen(argv[2], "wb");
    if (!fout) { perror("open output"); return 9; }
    fwrite(&n, 4, 1, fout);
    fwrite(&n_out, 4, 1, fout);
    for (int k = 0; k < n_out; ++k) {
        int r = order[k];
        fwrite(&h_sc[r], 4, 1, fout);
        fwrite(&h_L[r], 4, 1, fout);
        fwrite(&h_ov[r], 4, 1, fout);
        int base = r * n;
        for (int i = 0; i < n; ++i) {
            float buf[3] = {h_ox[base + i], h_oy[base + i], h_oa[base + i]};
            fwrite(buf, 4, 3, fout);
        }
    }
    fclose(fout);

    printf("{\"gpu\":\"%s\",\"reps\":%d,\"n\":%d,\"best_L\":%.6f,\"best_ov\":%.6f,\"best_sc\":%.6f}\n",
           prop.name, REPS, n, h_L[order[0]], h_ov[order[0]], h_sc[order[0]]);

    free(h_in_x); free(h_in_y); free(h_in_a); free(h_in_m);
    free(h_ox); free(h_oy); free(h_oa); free(h_sc); free(h_L); free(h_ov);
    cudaFree(d_ix); cudaFree(d_iy); cudaFree(d_ia); cudaFree(d_im);
    cudaFree(d_ox); cudaFree(d_oy); cudaFree(d_oa); cudaFree(d_sc); cudaFree(d_L); cudaFree(d_ov);
    return 0;
}
