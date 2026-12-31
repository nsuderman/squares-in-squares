use crate::dd_sat::center_packing;
use crate::geom::{max_violations, measure_side, SpatialGrid};
use crate::hopper::find_top_voids;
use crate::lbfgs::Lbfgs;
use crate::model::{append_candidate_jsonl, Packing, Square};
use crate::polish::coarse_untangle;
use crate::slp::{slp_compact_with_ctx, slp_polish, HighsCtx};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[inline]
fn sabs(z: f64, eps: f64) -> (f64, f64) {
    let r = (z * z + eps * eps).sqrt();
    (r, z / r)
}

#[inline]
fn pair_key(i: usize, j: usize) -> u64 {
    let (a, b) = if i < j { (i, j) } else { (j, i) };
    ((a as u64) << 32) | (b as u64)
}

#[derive(Clone, Debug)]
pub struct AlmParams {
    pub tau_smin: f64,
    pub eps_abs: f64,
    pub clearance: f64,
    pub l_weight: f64,
}

#[derive(Clone, Debug)]
pub struct AlmState {
    pub lambda_pair: HashMap<u64, f64>,
    pub mu_wall: Vec<[f64; 4]>,
    pub rho: f64,
}

impl AlmState {
    pub fn new(n: usize, rho: f64) -> Self {
        Self {
            lambda_pair: HashMap::with_capacity(n * 6),
            mu_wall: vec![[0.0; 4]; n],
            rho,
        }
    }

    pub fn clear(&mut self, rho: f64) {
        self.lambda_pair.clear();
        for m in &mut self.mu_wall {
            *m = [0.0; 4];
        }
        self.rho = rho;
    }
}

/// Smooth SAT overlap `smin` between squares `i` and `j` using identical formula as `eval_alm_and_grad`.
#[inline]
fn smooth_pair_smin(
    xi: f64,
    yi: f64,
    si: f64,
    ci: f64,
    xj: f64,
    yj: f64,
    sj: f64,
    cj: f64,
    h: f64,
    eps: f64,
    inv_tau: f64,
    tau: f64,
    _ln4_tau: f64,
) -> f64 {
    let dx = xj - xi;
    let dy = yj - yi;
    let sdt = sj * ci - cj * si;
    let cdt = cj * ci + sj * si;
    let acdt = (cdt * cdt + eps * eps).sqrt();
    let asdt = (sdt * sdt + eps * eps).sqrt();
    let limit = h + h * (acdt + asdt);

    let p0 = dx * ci + dy * si;
    let p1 = -dx * si + dy * ci;
    let p2 = dx * cj + dy * sj;
    let p3 = -dx * sj + dy * cj;

    let o0 = limit - (p0 * p0 + eps * eps).sqrt();
    let o1 = limit - (p1 * p1 + eps * eps).sqrt();
    let o2 = limit - (p2 * p2 + eps * eps).sqrt();
    let o3 = limit - (p3 * p3 + eps * eps).sqrt();
    let m = o0.min(o1).min(o2.min(o3));

    let e0 = (-(o0 - m) * inv_tau).exp();
    let e1 = (-(o1 - m) * inv_tau).exp();
    let e2 = (-(o2 - m) * inv_tau).exp();
    let e3 = (-(o3 - m) * inv_tau).exp();
    m - tau * (e0 + e1 + e2 + e3).ln()
}

/// Exact C¹ Hestenes-Powell Augmented Lagrangian energy & analytical gradient over `z = [x,y,t,..., L]`.
/// Subtracts `lam^2 / (2*rho)` and `mu^2 / (2*rho)` for ALL stored duals so the objective is strictly C¹
/// across `u = 0` when constraints activate/deactivate during L-BFGS line search.
pub fn eval_alm_and_grad(
    z: &[f64],
    n: usize,
    params: &AlmParams,
    alm: &AlmState,
    grad: &mut [f64],
    grid: &mut SpatialGrid,
    sin_c: &mut Vec<f64>,
    cos_c: &mut Vec<f64>,
) -> f64 {
    let side_box = z[3 * n];
    let eff_side = 1.0 + params.clearance;
    let h = 0.5 * eff_side;
    let eps = params.eps_abs;
    let tau = params.tau_smin;
    let inv_tau = 1.0 / tau;
    let ln4_tau = tau * 4.0f64.ln();
    let max_d = eff_side * std::f64::consts::SQRT_2 + 4.0 * eps + ln4_tau + 0.08;
    let max_d2 = max_d * max_d;
    let rho = alm.rho;
    let inv_2rho = 0.5 / rho;

    for g in grad.iter_mut().take(3 * n + 1) {
        *g = 0.0;
    }

    // Constant -lam^2/(2*rho) and -mu^2/(2*rho) baselines for C¹ continuity across u = 0
    let mut energy = params.l_weight * side_box;
    let mut dl_acc = params.l_weight;
    for &lam in alm.lambda_pair.values() {
        energy -= lam * lam * inv_2rho;
    }
    sin_c.clear();
    cos_c.clear();
    sin_c.reserve(n);
    cos_c.reserve(n);

    // 1. Wall constraints
    for i in 0..n {
        let xi = z[3 * i];
        let yi = z[3 * i + 1];
        let ti = z[3 * i + 2];
        let (si, ci) = ti.sin_cos();
        sin_c.push(si);
        cos_c.push(ci);
        let (ac, dac) = sabs(ci, eps);
        let (asn, dasn) = sabs(si, eps);
        let r = h * (ac + asn);
        let dr_dt = h * (-dac * si + dasn * ci);
        let mu = alm.mu_wall[i];

        energy -= (mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2] + mu[3] * mu[3]) * inv_2rho;

        let u0 = mu[0] + rho * (r - xi);
        if u0 > 0.0 {
            energy += u0 * u0 * inv_2rho;
            grad[3 * i] -= u0;
            grad[3 * i + 2] += u0 * dr_dt;
        }
        let u1 = mu[1] + rho * (xi + r - side_box);
        if u1 > 0.0 {
            energy += u1 * u1 * inv_2rho;
            grad[3 * i] += u1;
            grad[3 * i + 2] += u1 * dr_dt;
            dl_acc -= u1;
        }
        let u2 = mu[2] + rho * (r - yi);
        if u2 > 0.0 {
            energy += u2 * u2 * inv_2rho;
            grad[3 * i + 1] -= u2;
            grad[3 * i + 2] += u2 * dr_dt;
        }
        let u3 = mu[3] + rho * (yi + r - side_box);
        if u3 > 0.0 {
            energy += u3 * u3 * inv_2rho;
            grad[3 * i + 1] += u3;
            grad[3 * i + 2] += u3 * dr_dt;
            dl_acc -= u3;
        }
    }
    grad[3 * n] = dl_acc;

    // 2. Pairwise ALM terms via SpatialGrid
    grid.build(z, n);
    let has_duals = !alm.lambda_pair.is_empty();
    grid.for_each_pair(z, n, |i, j| {
        let xi = z[3 * i];
        let yi = z[3 * i + 1];
        let xj = z[3 * j];
        let yj = z[3 * j + 1];
        let dx = xj - xi;
        let dy = yj - yi;
        if dx * dx + dy * dy >= max_d2 {
            return;
        }

        let lam = if has_duals {
            alm.lambda_pair.get(&pair_key(i, j)).copied().unwrap_or(0.0)
        } else {
            0.0
        };

        let si = sin_c[i];
        let ci = cos_c[i];
        let sj = sin_c[j];
        let cj = cos_c[j];

        let sdt = sj * ci - cj * si;
        let cdt = cj * ci + sj * si;
        let (acdt, dacdt) = sabs(cdt, eps);
        let (asdt, dasdt) = sabs(sdt, eps);
        let h_proj = h * (acdt + asdt);
        let dh_ddt = h * (-dacdt * sdt + dasdt * cdt);
        let limit = h + h_proj;

        let p0 = dx * ci + dy * si;
        let p1 = -dx * si + dy * ci;
        let p2 = dx * cj + dy * sj;
        let p3 = -dx * sj + dy * cj;

        let (ap0, dap0) = sabs(p0, eps);
        let (ap1, dap1) = sabs(p1, eps);
        let (ap2, dap2) = sabs(p2, eps);
        let (ap3, dap3) = sabs(p3, eps);

        let o0 = limit - ap0;
        let o1 = limit - ap1;
        let o2 = limit - ap2;
        let o3 = limit - ap3;
        let m = o0.min(o1).min(o2.min(o3));

        let e0 = (-(o0 - m) * inv_tau).exp();
        let e1 = (-(o1 - m) * inv_tau).exp();
        let e2 = (-(o2 - m) * inv_tau).exp();
        let e3 = (-(o3 - m) * inv_tau).exp();
        let esum = e0 + e1 + e2 + e3;
        let smin = m - tau * esum.ln();

        let u = lam + rho * smin;
        if u <= 0.0 {
            return;
        }

        energy += u * u * inv_2rho;
        let scale = u / esum;
        let w0 = scale * e0;
        let w1 = scale * e1;
        let w2 = scale * e2;
        let w3 = scale * e3;

        let dh_total = (w0 + w1 + w2 + w3) * dh_ddt;
        let mut g_ti = -dh_total;
        let mut g_tj = dh_total;
        let mut g_dx = 0.0f64;
        let mut g_dy = 0.0f64;

        let c0 = -w0 * dap0;
        g_dx += c0 * ci;
        g_dy += c0 * si;
        g_ti += c0 * (-dx * si + dy * ci);

        let c1 = -w1 * dap1;
        g_dx += c1 * (-si);
        g_dy += c1 * ci;
        g_ti += c1 * (-dx * ci - dy * si);

        let c2 = -w2 * dap2;
        g_dx += c2 * cj;
        g_dy += c2 * sj;
        g_tj += c2 * (-dx * sj + dy * cj);

        let c3 = -w3 * dap3;
        g_dx += c3 * (-sj);
        g_dy += c3 * cj;
        g_tj += c3 * (-dx * cj - dy * sj);

        grad[3 * i] -= g_dx;
        grad[3 * i + 1] -= g_dy;
        grad[3 * i + 2] += g_ti;
        grad[3 * j] += g_dx;
        grad[3 * j + 1] += g_dy;
        grad[3 * j + 2] += g_tj;
    });

    energy
}

/// Update sparse ALM dual multipliers `lambda_pair`, `mu_wall` and prune inactive pairs.
fn update_alm_duals(z: &[f64], n: usize, params: &AlmParams, alm: &mut AlmState, grid: &mut SpatialGrid) {
    let side_box = z[3 * n];
    let eff_side = 1.0 + params.clearance;
    let h = 0.5 * eff_side;
    let eps = params.eps_abs;
    let tau = params.tau_smin;
    let inv_tau = 1.0 / tau;
    let ln4_tau = tau * 4.0f64.ln();
    let max_d = eff_side * std::f64::consts::SQRT_2 + 4.0 * eps + ln4_tau + 0.08;
    let max_d2 = max_d * max_d;
    let rho = alm.rho;
    let dual_cap = 1e4;

    let mut sin_c = Vec::with_capacity(n);
    let mut cos_c = Vec::with_capacity(n);
    for i in 0..n {
        let xi = z[3 * i];
        let yi = z[3 * i + 1];
        let ti = z[3 * i + 2];
        let (si, ci) = ti.sin_cos();
        sin_c.push(si);
        cos_c.push(ci);
        let r = h * ((ci * ci + eps * eps).sqrt() + (si * si + eps * eps).sqrt());
        let vs = [r - xi, xi + r - side_box, r - yi, yi + r - side_box];
        for w in 0..4 {
            alm.mu_wall[i][w] = (alm.mu_wall[i][w] + rho * vs[w]).clamp(0.0, dual_cap);
        }
    }

    let mut next_lam: HashMap<u64, f64> = HashMap::with_capacity(alm.lambda_pair.len().max(n * 4));
    grid.build(z, n);
    grid.for_each_pair(z, n, |i, j| {
        let dx = z[3 * j] - z[3 * i];
        let dy = z[3 * j + 1] - z[3 * i + 1];
        if dx * dx + dy * dy >= max_d2 {
            return;
        }
        let _ = ln4_tau;
        let smin = smooth_pair_smin(
            z[3 * i],
            z[3 * i + 1],
            sin_c[i],
            cos_c[i],
            z[3 * j],
            z[3 * j + 1],
            sin_c[j],
            cos_c[j],
            h,
            eps,
            inv_tau,
            tau,
            ln4_tau,
        );
        let k = pair_key(i, j);
        let old = alm.lambda_pair.get(&k).copied().unwrap_or(0.0);
        let new_l = (old + rho * smin).clamp(0.0, dual_cap);
        if new_l > 1e-12 {
            next_lam.insert(k, new_l);
        }
    });
    // Any existing key missing from the spatial grid is well-separated -> decays to 0 and is pruned.
    alm.lambda_pair = next_lam;
}

/// Allocation-light L-BFGS workspace for joint `(x, y, theta, L)` ALM minimization.
pub struct AlmLbfgs {
    m: usize,
    s_hist: Vec<Vec<f64>>,
    y_hist: Vec<Vec<f64>>,
    rho_hist: Vec<f64>,
    q: Vec<f64>,
    alpha: Vec<f64>,
    z_new: Vec<f64>,
    g: Vec<f64>,
    g_new: Vec<f64>,
    d: Vec<f64>,
    grid: SpatialGrid,
    sin_c: Vec<f64>,
    cos_c: Vec<f64>,
    alm: AlmState,
}

impl AlmLbfgs {
    pub fn new(m: usize, max_n: usize) -> Self {
        Self {
            m,
            s_hist: Vec::with_capacity(m),
            y_hist: Vec::with_capacity(m),
            rho_hist: Vec::with_capacity(m),
            q: Vec::new(),
            alpha: Vec::new(),
            z_new: Vec::new(),
            g: Vec::new(),
            g_new: Vec::new(),
            d: Vec::new(),
            grid: SpatialGrid::new(1.65),
            sin_c: Vec::with_capacity(max_n),
            cos_c: Vec::with_capacity(max_n),
            alm: AlmState::new(max_n, 30.0),
        }
    }

    fn reset(&mut self, dim: usize) {
        self.s_hist.clear();
        self.y_hist.clear();
        self.rho_hist.clear();
        self.q.resize(dim, 0.0);
        self.alpha.resize(dim, 0.0);
        self.z_new.resize(dim, 0.0);
        self.g.resize(dim, 0.0);
        self.g_new.resize(dim, 0.0);
        self.d.resize(dim, 0.0);
    }

    fn compute_direction(&mut self) {
        let dim = self.g.len();
        let k = self.s_hist.len();
        self.q.copy_from_slice(&self.g);
        for i in (0..k).rev() {
            let mut dot = 0.0;
            let si = &self.s_hist[i];
            for j in 0..dim {
                dot += si[j] * self.q[j];
            }
            let a = self.rho_hist[i] * dot;
            self.alpha[i] = a;
            let yi = &self.y_hist[i];
            for j in 0..dim {
                self.q[j] -= a * yi[j];
            }
        }
        let gamma = if k > 0 {
            let sk = &self.s_hist[k - 1];
            let yk = &self.y_hist[k - 1];
            let mut sy = 0.0;
            let mut yy = 0.0;
            for j in 0..dim {
                sy += sk[j] * yk[j];
                yy += yk[j] * yk[j];
            }
            if yy > 1e-30 && sy > 0.0 {
                sy / yy
            } else {
                1.0
            }
        } else {
            1.0
        };
        for j in 0..dim {
            self.d[j] = gamma * self.q[j];
        }
        for i in 0..k {
            let mut dot = 0.0;
            let yi = &self.y_hist[i];
            for j in 0..dim {
                dot += yi[j] * self.d[j];
            }
            let beta = self.rho_hist[i] * dot;
            let si = &self.s_hist[i];
            let diff = self.alpha[i] - beta;
            for j in 0..dim {
                self.d[j] += si[j] * diff;
            }
        }
        for j in 0..dim {
            self.d[j] = -self.d[j];
        }
    }

    fn push_pair(&mut self, z: &[f64]) {
        let dim = z.len();
        let mut sy = 0.0;
        for j in 0..dim {
            sy += (self.z_new[j] - z[j]) * (self.g_new[j] - self.g[j]);
        }
        if sy > 1e-24 {
            let (mut s, mut y) = if self.s_hist.len() == self.m {
                self.rho_hist.remove(0);
                (self.s_hist.remove(0), self.y_hist.remove(0))
            } else {
                (vec![0.0; dim], vec![0.0; dim])
            };
            for j in 0..dim {
                s[j] = self.z_new[j] - z[j];
                y[j] = self.g_new[j] - self.g[j];
            }
            self.s_hist.push(s);
            self.y_hist.push(y);
            self.rho_hist.push(1.0 / sy);
        }
    }

    fn minimize_stage(
        &mut self,
        z: &mut [f64],
        n: usize,
        params: &AlmParams,
        max_iters: usize,
    ) -> f64 {
        let dim = 3 * n + 1;
        let lb_l = (n as f64).sqrt();
        self.reset(dim);
        let mut f = eval_alm_and_grad(
            z,
            n,
            params,
            &self.alm,
            &mut self.g,
            &mut self.grid,
            &mut self.sin_c,
            &mut self.cos_c,
        );

        for _iter in 0..max_iters {
            self.compute_direction();
            let mut gtd = 0.0;
            for j in 0..dim {
                gtd += self.g[j] * self.d[j];
            }
            if !gtd.is_finite() || gtd >= 0.0 {
                self.s_hist.clear();
                self.y_hist.clear();
                self.rho_hist.clear();
                let mut gnorm2 = 0.0;
                for j in 0..dim {
                    self.d[j] = -self.g[j];
                    gnorm2 += self.g[j] * self.g[j];
                }
                gtd = -gnorm2;
                if gnorm2 < 1e-24 {
                    break;
                }
            }

            let mut max_disp = 0.0f64;
            for j in 0..dim {
                let a = self.d[j].abs();
                if a > max_disp {
                    max_disp = a;
                }
            }
            let mut step = if max_disp > 0.35 { 0.35 / max_disp } else { 1.0 };

            let c1 = 1e-4;
            let mut accepted = false;
            let mut f_new = f;
            for _ in 0..16 {
                for j in 0..dim {
                    self.z_new[j] = z[j] + step * self.d[j];
                }
                if self.z_new[3 * n] < lb_l {
                    self.z_new[3 * n] = lb_l;
                }
                f_new = eval_alm_and_grad(
                    &self.z_new,
                    n,
                    params,
                    &self.alm,
                    &mut self.g_new,
                    &mut self.grid,
                    &mut self.sin_c,
                    &mut self.cos_c,
                );
                if f_new.is_finite() && f_new <= f + c1 * step * gtd {
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                if !self.s_hist.is_empty() {
                    self.s_hist.clear();
                    self.y_hist.clear();
                    self.rho_hist.clear();
                    continue;
                }
                break;
            }

            let df = f - f_new;
            self.push_pair(z);
            z.copy_from_slice(&self.z_new);
            self.g.copy_from_slice(&self.g_new);
            f = f_new;
            if df >= 0.0 && df < 1e-13 * (1.0 + f.abs()) {
                break;
            }
        }
        f
    }

    /// 6-stage smooth-to-sharp Hestenes-Powell ALM continuation quench.
    pub fn alm_quench(
        &mut self,
        start: &Packing,
        l_init: f64,
        cur_l_cap: f64,
        clearance: f64,
    ) -> AlmQuenchResult {
        let n = start.n;
        let mut z = Vec::with_capacity(3 * n + 1);
        for s in &start.squares {
            z.push(s.x);
            z.push(s.y);
            z.push(s.angle);
        }
        z.push(l_init.max((n as f64).sqrt() + 1e-4));

        if self.alm.mu_wall.len() != n {
            self.alm.mu_wall.resize(n, [0.0; 4]);
        }
        self.alm.clear(12.0);

        const STAGES: [(f64, f64, f64, usize); 6] = [
            (0.040, 0.030, 0.40, 70),
            (0.012, 0.010, 0.70, 70),
            (0.0035, 0.0025, 1.00, 70),
            (0.0010, 0.0006, 1.00, 70),
            (0.00025, 0.00015, 1.00, 70),
            (0.00006, 0.00003, 1.00, 80),
        ];

        let mut prev_viol = f64::INFINITY;
        let mut last_ov = f64::INFINITY;
        let mut last_wv = f64::INFINITY;

        for (si, &(tau, eps, lw, iters)) in STAGES.iter().enumerate() {
            let params = AlmParams {
                tau_smin: tau,
                eps_abs: eps,
                clearance,
                l_weight: lw,
            };
            self.minimize_stage(&mut z, n, &params, iters);
            let p_tmp = Packing::from_vec(n, &z[..3 * n]);
            let (ov, wv) = max_violations(&p_tmp.squares, z[3 * n], clearance);
            last_ov = ov;
            last_wv = wv;
            let max_v = ov.max(wv);

            if si == 2 && cur_l_cap.is_finite() && z[3 * n] > cur_l_cap + 0.08 && max_v > 0.025 {
                let mut packing = p_tmp;
                center_packing(&mut packing);
                return AlmQuenchResult {
                    l_side: z[3 * n],
                    packing,
                    max_ov: last_ov,
                    max_wv: last_wv,
                    feasible_near: false,
                };
            }

            if si + 1 < STAGES.len() {
                update_alm_duals(&z, n, &params, &mut self.alm, &mut self.grid);
                if max_v > 0.30 * prev_viol {
                    self.alm.rho = (self.alm.rho * 2.5).min(5e5);
                }
                prev_viol = max_v;
            }
        }

        let mut packing = Packing::from_vec(n, &z[..3 * n]);
        center_packing(&mut packing);
        let l_side = measure_side(&packing).max(z[3 * n]);
        AlmQuenchResult {
            packing,
            l_side,
            max_ov: last_ov,
            max_wv: last_wv,
            feasible_near: last_ov < 0.015 && last_wv < 0.015,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AlmQuenchResult {
    pub packing: Packing,
    pub l_side: f64,
    pub max_ov: f64,
    pub max_wv: f64,
    pub feasible_near: bool,
}

fn make_tilted_lattice_seed(n: usize, theta: f64, l_box: f64, rng: &mut ChaCha8Rng) -> Packing {
    let (st, ct) = theta.sin_cos();
    let cx = 0.5 * l_box;
    let cy = 0.5 * l_box;
    let m = ((n as f64).sqrt().ceil() as i32) + 6;
    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    for j in -m..=m {
        for i in -m..=m {
            let u = i as f64 * 1.01;
            let v = j as f64 * 1.01;
            let x = cx + u * ct - v * st;
            let y = cy + u * st + v * ct;
            if x >= 0.45 && x <= l_box - 0.45 && y >= 0.45 && y <= l_box - 0.45 {
                let d2 = (x - cx).powi(2) + (y - cy).powi(2);
                pts.push((d2, x, y));
            }
        }
    }
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let mut sqs = Vec::with_capacity(n);
    for k in 0..n {
        if k < pts.len() {
            let (_, x, y) = pts[k];
            sqs.push(Square {
                x: (x + rng.gen_range(-0.08..0.08)).clamp(0.5, l_box - 0.5),
                y: (y + rng.gen_range(-0.08..0.08)).clamp(0.5, l_box - 0.5),
                angle: theta + rng.gen_range(-0.05..0.05),
            });
        } else {
            sqs.push(Square {
                x: rng.gen_range(0.6..l_box - 0.6),
                y: rng.gen_range(0.6..l_box - 0.6),
                angle: rng.gen_range(-0.6..0.6),
            });
        }
    }
    Packing { n, squares: sqs }
}

fn make_dual_band_seed(n: usize, theta1: f64, theta2: f64, l_box: f64, rng: &mut ChaCha8Rng) -> Packing {
    let k = (l_box + 0.05).floor().max(2.0) as usize;
    let w_band = rng.gen_range(4.0..=(0.35 * l_box).max(4.5));
    let mut sqs = Vec::with_capacity(n);
    for ix in 0..k {
        for iy in 0..k {
            if sqs.len() >= n {
                break;
            }
            let x = (ix as f64 + 0.5).min(l_box - 0.5);
            let y = (iy as f64 + 0.5).min(l_box - 0.5);
            let ang = if x < w_band {
                theta1
            } else if y < w_band {
                theta2
            } else {
                0.0
            };
            sqs.push(Square {
                x: (x + rng.gen_range(-0.04..0.04)).clamp(0.5, l_box - 0.5),
                y: (y + rng.gen_range(-0.04..0.04)).clamp(0.5, l_box - 0.5),
                angle: ang + rng.gen_range(-0.03..0.03),
            });
        }
    }
    while sqs.len() < n {
        sqs.push(Square {
            x: rng.gen_range(0.6..l_box - 0.6),
            y: rng.gen_range(0.6..l_box - 0.6),
            angle: rng.gen_range(-0.5..0.5),
        });
    }
    Packing { n, squares: sqs }
}

fn make_random_cloud_seed(n: usize, l_box: f64, rng: &mut ChaCha8Rng) -> Packing {
    let sqs = (0..n)
        .map(|_| Square {
            x: rng.gen_range(0.55..l_box - 0.55),
            y: rng.gen_range(0.55..l_box - 0.55),
            angle: rng.gen_range(-std::f64::consts::FRAC_PI_4..std::f64::consts::FRAC_PI_4),
        })
        .collect();
    Packing { n, squares: sqs }
}

fn build_seed_bank(store_dir: &Path, n: usize, cur_p: &Packing, cur_l: f64) -> Vec<Packing> {
    let mut seeds = Vec::new();
    seeds.push(cur_p.clone());

    // Top 12 near-band single-square removals from store[n+1]
    if n + 1 <= 1000 {
        if let Ok((p_hi, _)) = Packing::load_from_store_dir(store_dir, n + 1) {
            let tilted_pts: Vec<(f64, f64)> = p_hi
                .squares
                .iter()
                .filter(|s| s.angle.abs() > 3.0f64.to_radians())
                .map(|s| (s.x, s.y))
                .collect();
            let mut scored: Vec<(usize, usize)> = Vec::new();
            for (i, s) in p_hi.squares.iter().enumerate() {
                let near_t = tilted_pts
                    .iter()
                    .any(|&(tx, ty)| (tx - s.x).powi(2) + (ty - s.y).powi(2) <= 2.2 * 2.2);
                if !near_t && !tilted_pts.is_empty() {
                    continue;
                }
                let deg = p_hi
                    .squares
                    .iter()
                    .enumerate()
                    .filter(|&(j, o)| j != i && (o.x - s.x).powi(2) + (o.y - s.y).powi(2) <= 1.55 * 1.55)
                    .count();
                scored.push((deg, i));
            }
            scored.sort_by(|a, b| b.0.cmp(&a.0));
            for &(_, drop_i) in scored.iter().take(12) {
                let mut sqs = Vec::with_capacity(n);
                for (i, &s) in p_hi.squares.iter().enumerate() {
                    if i != drop_i {
                        sqs.push(s);
                    }
                }
                let mut p = Packing { n, squares: sqs };
                center_packing(&mut p);
                seeds.push(p);
            }
        }
    }

    // Top 6 void insertions from store[n-1]
    if n >= 11 {
        if let Ok((p_lo, l_lo)) = Packing::load_from_store_dir(store_dir, n - 1) {
            let voids = find_top_voids(&p_lo, l_lo.max(cur_l), 0.35, 6);
            for (vx, vy, _) in voids {
                let mut sqs = p_lo.squares.clone();
                sqs.push(Square {
                    x: vx,
                    y: vy,
                    angle: 0.0,
                });
                let mut p = Packing { n, squares: sqs };
                center_packing(&mut p);
                seeds.push(p);
            }
        }
    }

    // Fresh global non-donor seeds
    let mut rng = ChaCha8Rng::seed_from_u64(0xF0_A1_u64.wrapping_add(n as u64));
    for deg in [18.0f64, 22.0, 25.0, 28.0, 45.0] {
        seeds.push(make_tilted_lattice_seed(n, deg.to_radians(), cur_l + 0.12, &mut rng));
    }
    seeds.push(make_dual_band_seed(n, 23.0f64.to_radians(), -25.0f64.to_radians(), cur_l + 0.12, &mut rng));
    seeds.push(make_dual_band_seed(n, 19.0f64.to_radians(), 27.0f64.to_radians(), cur_l + 0.12, &mut rng));
    seeds
}

/// Apply one of 5 large structural moves suited to smooth ALM continuation quenching.
fn apply_macro_move(
    base: &Packing,
    l_base: f64,
    move_id: usize,
    rng: &mut ChaCha8Rng,
) -> (Packing, f64) {
    let n = base.n;
    let mut p = base.clone();
    match move_id {
        0 => {
            // Move 1: Band-Domain Rotation & Shear
            let horizontal = rng.gen_bool(0.5);
            let frac = rng.gen_range(0.20..0.45);
            let coord_lo = rng.gen_range(0.0..(1.0 - frac));
            let coord_hi = coord_lo + frac;
            let d_ang_deg: f64 = rng.gen_range(4.0..25.0) * if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            let d_ang = d_ang_deg.to_radians();
            for s in &mut p.squares {
                let c = if horizontal { s.y / l_base } else { s.x / l_base };
                if c >= coord_lo && c <= coord_hi {
                    s.angle += d_ang;
                    s.x += rng.gen_range(-0.06..0.06);
                    s.y += rng.gen_range(-0.06..0.06);
                }
            }
            (p, l_base + 0.08)
        }
        1 => {
            // Move 2: Macro Collective Fluid Shake
            let prob = rng.gen_range(0.30..=1.0);
            let sig_xy = rng.gen_range(0.10..0.30);
            let sig_t = rng.gen_range(0.12..0.45);
            for s in &mut p.squares {
                if rng.gen::<f64>() < prob {
                    s.x += rng.gen_range(-sig_xy..sig_xy);
                    s.y += rng.gen_range(-sig_xy..sig_xy);
                    s.angle += rng.gen_range(-sig_t..sig_t);
                }
            }
            (p, l_base + 0.10)
        }
        2 => {
            // Move 3: Defect Teleport / Patch Melt
            let k = rng.gen_range(2..=8).min(n);
            let voids = find_top_voids(&p, l_base, 0.40, k);
            let mut picks: Vec<usize> = (0..n).collect();
            for i in 0..k {
                let j = rng.gen_range(i..n);
                picks.swap(i, j);
            }
            for (idx, &(vx, vy, _)) in picks.iter().take(k).zip(voids.iter()) {
                p.squares[*idx].x = vx + rng.gen_range(-0.08..0.08);
                p.squares[*idx].y = vy + rng.gen_range(-0.08..0.08);
                p.squares[*idx].angle = rng.gen_range(-std::f64::consts::FRAC_PI_4..std::f64::consts::FRAC_PI_4);
            }
            (p, l_base + 0.06)
        }
        3 => {
            // Move 4: Upright-to-Tilted Patch Flip
            let w = rng.gen_range(3.0..5.2);
            let x0 = rng.gen_range(0.0..(l_base - w).max(0.1));
            let y0 = rng.gen_range(0.0..(l_base - w).max(0.1));
            let ang = rng.gen_range(18.0..35.0f64).to_radians() * if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            for s in &mut p.squares {
                if s.x >= x0 && s.x <= x0 + w && s.y >= y0 && s.y <= y0 + w {
                    s.angle = ang + rng.gen_range(-0.04..0.04);
                }
            }
            (p, l_base + 0.08)
        }
        _ => {
            // Move 5: Unperturbed Transfer / Fresh Start
            (p, l_base + 0.05)
        }
    }
}

pub struct FqAlmResult {
    pub best_packing: Packing,
    pub best_l: f64,
    pub best_tag: String,
    pub improved: bool,
    pub quenches: u64,
    pub alm_near: u64,
    pub slp_ok: u64,
    pub distinct_basins: usize,
    pub closest_miss_l: f64,
    pub wins: u64,
}

fn tilted_bucket(p: &Packing) -> usize {
    p.squares
        .iter()
        .filter(|s| s.angle.abs() > 3.0f64.to_radians())
        .count()
        / 8
}

pub fn run_fq_alm_search(
    store_dir: &Path,
    n: usize,
    seconds: f64,
    threads: usize,
    seed: u64,
    clearance: f64,
    out_jsonl: &Path,
) -> Result<FqAlmResult, String> {
    let clr = clearance.max(1.5e-13);
    let (cur_p, cur_l) = Packing::load_from_store_dir(store_dir, n)?;
    let seed_bank = build_seed_bank(store_dir, n, &cur_p, cur_l);
    let deadline = Instant::now() + Duration::from_secs_f64(seconds.max(0.5));
    let n_threads = threads.max(1);

    let quenches = AtomicU64::new(0);
    let alm_near = AtomicU64::new(0);
    let slp_ok = AtomicU64::new(0);
    let wins = AtomicU64::new(0);
    let stop = AtomicBool::new(false);

    let best_state = Mutex::new((cur_l, cur_p.clone(), String::from("cur")));
    let archive: Mutex<Vec<(f64, usize, Packing)>> = Mutex::new(
        seed_bank
            .iter()
            .take(16)
            .map(|p| (measure_side(p), tilted_bucket(p), p.clone()))
            .collect(),
    );
    let basins: Mutex<HashSet<i64>> = Mutex::new(HashSet::new());
    let closest_miss = Mutex::new(f64::INFINITY);

    rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build_global()
        .ok();

    (0..n_threads).into_par_iter().for_each(|tid| {
        let mut rng = ChaCha8Rng::seed_from_u64(
            seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add((n as u64) << 16)
                .wrapping_add(tid as u64),
        );
        let t_chain = 3e-4 * (1.5e-2f64 / 3e-4).powf(tid as f64 / (n_threads.saturating_sub(1).max(1) as f64));
        let mut alm_ws = AlmLbfgs::new(10, n);
        let mut lbfgs = Lbfgs::new(10);
        let mut ctx = HighsCtx::new();
        ctx.set_time_limit(4.0);

        let mut local_p = seed_bank[tid % seed_bank.len()].clone();
        let mut local_l = cur_l;

        while Instant::now() < deadline && !stop.load(Ordering::Relaxed) {
            let pick = rng.gen::<f64>();
            let (base_p, base_l, is_fresh) = if pick < 0.40 {
                (local_p.clone(), local_l, false)
            } else if pick < 0.70 {
                let arch = archive.lock().unwrap();
                let idx = rng.gen_range(0..arch.len());
                (arch[idx].2.clone(), arch[idx].0.min(cur_l + 0.08), true)
            } else if pick < 0.85 {
                let b = best_state.lock().unwrap();
                (b.1.clone(), b.0, false)
            } else {
                let fp = match rng.gen_range(0..3) {
                    0 => make_tilted_lattice_seed(n, rng.gen_range(16.0..38.0f64).to_radians(), cur_l + 0.14, &mut rng),
                    1 => make_dual_band_seed(n, rng.gen_range(16.0..30.0f64).to_radians(), -rng.gen_range(16.0..30.0f64).to_radians(), cur_l + 0.14, &mut rng),
                    _ => make_random_cloud_seed(n, cur_l + 0.15, &mut rng),
                };
                (fp, cur_l + 0.14, true)
            };

            let move_id = if is_fresh && rng.gen_bool(0.55) {
                4
            } else {
                rng.gen_range(0..4)
            };
            let (cand_p, l_init) = apply_macro_move(&base_p, base_l, move_id, &mut rng);

            let cap = best_state.lock().unwrap().0;
            let qres = alm_ws.alm_quench(&cand_p, l_init, cap, clr);
            quenches.fetch_add(1, Ordering::Relaxed);

            if !qres.feasible_near || qres.l_side >= cap + 0.025 {
                continue;
            }
            alm_near.fetch_add(1, Ordering::Relaxed);

            let pre = if qres.max_ov > 1.5e-3 || qres.max_wv > 1.5e-3 {
                coarse_untangle(&qres.packing, &mut lbfgs, qres.l_side + 0.008, 120)
            } else {
                qres.packing
            };

            let Some(slp_r) = slp_compact_with_ctx(&mut ctx, &pre, clr, 18, 0.010, 1e-11) else {
                continue;
            };
            slp_ok.fetch_add(1, Ordering::Relaxed);
            let l_slp = slp_r.l_side;

            {
                let mut bs = basins.lock().unwrap();
                bs.insert((l_slp * 1e5).round() as i64);
            }
            if (l_slp - cur_l).abs() > 1e-9 && l_slp > cur_l - 1e-11 {
                let mut cm = closest_miss.lock().unwrap();
                if l_slp < *cm {
                    *cm = l_slp;
                }
            }

            // Metropolis basin chain update
            let dl = l_slp - local_l;
            if dl < 0.0 || rng.gen::<f64>() < (-dl / t_chain).exp() {
                local_p = slp_r.packing.clone();
                local_l = l_slp;
            }

            // Update diverse shared archive
            if l_slp < cur_l + 0.015 {
                let mut arch = archive.lock().unwrap();
                let key_l = (l_slp * 1e4).round() as i64;
                let tb = tilted_bucket(&slp_r.packing);
                let dup = arch.iter().any(|(al, ab, _)| (*al * 1e4).round() as i64 == key_l && *ab == tb);
                if !dup {
                    arch.push((l_slp, tb, slp_r.packing.clone()));
                    arch.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                    arch.truncate(16);
                }
            }

            // Check strict improvement over global best
            let is_cand_win = {
                let b = best_state.lock().unwrap();
                l_slp < b.0 - 1e-11
            };
            if is_cand_win {
                let (win_p, win_l) = match slp_polish(&slp_r.packing, clr) {
                    Some(pr) if pr.l_side < l_slp => (pr.packing, pr.l_side),
                    _ => (slp_r.packing, l_slp),
                };
                let mut b = best_state.lock().unwrap();
                if win_l < b.0 - 1e-11 {
                    b.0 = win_l;
                    b.1 = win_p;
                    b.2 = format!("fq_alm_m{}", move_id);
                    wins.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    });

    let (best_l, best_packing, best_tag) = best_state.into_inner().unwrap();
    let q_tot = quenches.load(Ordering::Relaxed);
    let near_tot = alm_near.load(Ordering::Relaxed);
    let ok_tot = slp_ok.load(Ordering::Relaxed);
    let win_tot = wins.load(Ordering::Relaxed);
    let n_basins = basins.into_inner().unwrap().len();
    let cm = closest_miss.into_inner().unwrap();
    let improved = best_l < cur_l - 1e-11;

    println!(
        "fq-alm n={} base_L={:.10} best_L={:.10} delta={:+.3e} quenches={} ({:.1}/s) alm_near={} slp_ok={} basins={} closest_L={:.8} wins={}",
        n,
        cur_l,
        best_l,
        best_l - cur_l,
        q_tot,
        q_tot as f64 / seconds.max(0.1),
        near_tot,
        ok_tot,
        n_basins,
        cm,
        win_tot
    );

    if improved {
        let cand = best_packing.to_candidate_record_verbatim(&best_tag);
        append_candidate_jsonl(out_jsonl, &cand)?;
    }

    Ok(FqAlmResult {
        best_packing,
        best_l,
        best_tag,
        improved,
        quenches: q_tot,
        alm_near: near_tot,
        slp_ok: ok_tot,
        distinct_basins: n_basins,
        closest_miss_l: cm,
        wins: win_tot,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_alm_grad_finite_diff() {
        let n = 6;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut z = Vec::with_capacity(3 * n + 1);
        for _ in 0..n {
            z.push(rng.gen_range(0.1..2.4));
            z.push(rng.gen_range(0.1..2.4));
            z.push(rng.gen_range(-0.6..0.6));
        }
        z.push(2.55);

        let params = AlmParams {
            tau_smin: 0.008,
            eps_abs: 0.005,
            clearance: 1e-9,
            l_weight: 1.3,
        };
        let mut alm = AlmState::new(n, 45.0);
        alm.lambda_pair.insert(pair_key(0, 1), 2.5);
        alm.lambda_pair.insert(pair_key(2, 5), 0.7);
        alm.mu_wall[0][0] = 1.2;
        alm.mu_wall[3][1] = 0.8;
        alm.mu_wall[4][3] = 1.9;

        let mut g = vec![0.0; 3 * n + 1];
        let mut grid = SpatialGrid::new(1.65);
        let mut sc = Vec::new();
        let mut cc = Vec::new();
        let _f0 = eval_alm_and_grad(&z, n, &params, &alm, &mut g, &mut grid, &mut sc, &mut cc);

        let h = 1e-7;
        let mut max_rel = 0.0f64;
        let mut g_tmp = vec![0.0; 3 * n + 1];
        for k in 0..(3 * n + 1) {
            let orig = z[k];
            z[k] = orig + h;
            let fp = eval_alm_and_grad(&z, n, &params, &alm, &mut g_tmp, &mut grid, &mut sc, &mut cc);
            z[k] = orig - h;
            let fm = eval_alm_and_grad(&z, n, &params, &alm, &mut g_tmp, &mut grid, &mut sc, &mut cc);
            z[k] = orig;
            let fd = (fp - fm) / (2.0 * h);
            let denom = 1.0f64.max(fd.abs()).max(g[k].abs());
            let rel = (fd - g[k]).abs() / denom;
            if rel > max_rel {
                max_rel = rel;
            }
        }
        eprintln!("ALM grad finite-diff max_rel_err = {:.3e}", max_rel);
        assert!(max_rel < 1e-5, "ALM gradient mismatch: max_rel={}", max_rel);
    }

    #[test]
    fn test_fq_alm_random_n5_n11() {
        let mut ctx = HighsCtx::new();
        ctx.set_time_limit(2.0);
        let clr = 1e-10;

        // 1. n=5 from pure random starts -> s(5) = 2 + 1/sqrt(2) = 2.70710678...
        let mut rng = ChaCha8Rng::seed_from_u64(12345);
        let mut ws5 = AlmLbfgs::new(10, 5);
        let mut best5 = f64::INFINITY;
        for k in 0..20 {
            let p0 = make_random_cloud_seed(5, 3.0, &mut rng);
            let q = ws5.alm_quench(&p0, 3.0, f64::INFINITY, clr);
            let s_l = if q.max_ov < 0.02 && q.max_wv < 0.02 {
                slp_compact_with_ctx(&mut ctx, &q.packing, clr, 20, 0.015, 1e-11).map(|s| s.l_side)
            } else {
                None
            };
            if k < 8 {
                eprintln!("  n=5 try {:2}: qL={:.5} ov={:.2e} wv={:.2e} slp={:?}", k, q.l_side, q.max_ov, q.max_wv, s_l);
            }
            if let Some(sl) = s_l {
                if sl < best5 {
                    best5 = sl;
                }
            }
            if best5 <= 2.70711 {
                break;
            }
        }
        eprintln!("fq_alm random n=5 best_L = {:.8} (opt=2.70710678)", best5);
        assert!(best5 <= 2.70711, "n=5 failed to reach opt: {}", best5);

        // 2. n=10 from pure random starts -> s(10) = 3 + 1/sqrt(2) = 3.70710678...
        let mut ws10 = AlmLbfgs::new(10, 10);
        let mut best10 = f64::INFINITY;
        for _ in 0..60 {
            let p0 = make_random_cloud_seed(10, 4.0, &mut rng);
            let q = ws10.alm_quench(&p0, 4.0, f64::INFINITY, clr);
            if q.max_ov < 0.02 && q.max_wv < 0.02 {
                if let Some(s) = slp_compact_with_ctx(&mut ctx, &q.packing, clr, 22, 0.015, 1e-11) {
                    if s.l_side < best10 {
                        best10 = s.l_side;
                    }
                }
            }
            if best10 <= 3.70711 {
                break;
            }
        }
        eprintln!("fq_alm random n=10 best_L = {:.8} (opt=3.70710678)", best10);
        assert!(best10 <= 3.70715, "n=10 failed to reach opt: {}", best10);

        // 3. n=11 across 300 parallel pure random starts -> s(11) ≈ 3.87708359...
        let best11 = (0..300u64)
            .into_par_iter()
            .filter_map(|k| {
                let mut r = ChaCha8Rng::seed_from_u64(9000 + k);
                let mut ws = AlmLbfgs::new(10, 11);
                let mut lc = HighsCtx::new();
                lc.set_time_limit(2.0);
                let p0 = make_random_cloud_seed(11, 4.15, &mut r);
                let q = ws.alm_quench(&p0, 4.15, f64::INFINITY, clr);
                if q.max_ov < 0.02 && q.max_wv < 0.02 {
                    slp_compact_with_ctx(&mut lc, &q.packing, clr, 22, 0.015, 1e-11).map(|s| s.l_side)
                } else {
                    None
                }
            })
            .reduce(|| f64::INFINITY, f64::min);
        eprintln!("fq_alm random n=11 (300 starts) best_L = {:.8} (opt=3.87708359)", best11);
        assert!(best11 <= 3.89, "n=11 failed to reach <= 3.89: {}", best11);
    }
}
