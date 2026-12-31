use crate::geom::{eval_energy_and_grad, max_violations, EnergyParams, SpatialGrid};
use crate::model::Packing;

/// Allocation-light L-BFGS workspace for fixed-L feasibility or joint-L compaction.
pub struct Lbfgs {
    m: usize,
    s_hist: Vec<Vec<f64>>,
    y_hist: Vec<Vec<f64>>,
    rho_hist: Vec<f64>,
    q: Vec<f64>,
    alpha: Vec<f64>,
    x_new: Vec<f64>,
    g: Vec<f64>,
    g_new: Vec<f64>,
    d: Vec<f64>,
    grid: SpatialGrid,
}

impl Lbfgs {
    pub fn new(m: usize) -> Self {
        Self {
            m,
            s_hist: Vec::with_capacity(m),
            y_hist: Vec::with_capacity(m),
            rho_hist: Vec::with_capacity(m),
            q: Vec::new(),
            alpha: Vec::new(),
            x_new: Vec::new(),
            g: Vec::new(),
            g_new: Vec::new(),
            d: Vec::new(),
            grid: SpatialGrid::new(1.55),
        }
    }

    fn reset(&mut self, dim: usize) {
        self.s_hist.clear();
        self.y_hist.clear();
        self.rho_hist.clear();
        self.q.resize(dim, 0.0);
        self.alpha.resize(dim, 0.0);
        self.x_new.resize(dim, 0.0);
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

    fn push_pair(&mut self, x: &[f64]) {
        let dim = x.len();
        let mut sy = 0.0;
        for j in 0..dim {
            sy += (self.x_new[j] - x[j]) * (self.g_new[j] - self.g[j]);
        }
        if sy > 1e-24 {
            let (mut s, mut y) = if self.s_hist.len() == self.m {
                self.rho_hist.remove(0);
                (self.s_hist.remove(0), self.y_hist.remove(0))
            } else {
                (vec![0.0; dim], vec![0.0; dim])
            };
            for j in 0..dim {
                s[j] = self.x_new[j] - x[j];
                y[j] = self.g_new[j] - self.g[j];
            }
            self.s_hist.push(s);
            self.y_hist.push(y);
            self.rho_hist.push(1.0 / sy);
        }
    }

    /// Minimize smooth overlap + wall energy at fixed box side `side_box`.
    /// Returns (final_energy, is_strictly_feasible_for_clearance).
    pub fn minimize_fixed_l(
        &mut self,
        x: &mut [f64],
        n: usize,
        side_box: f64,
        params: &EnergyParams,
        max_iters: usize,
        energy_tol: f64,
    ) -> (f64, bool) {
        let dim = 3 * n;
        self.reset(dim);
        let mut f = eval_energy_and_grad(x, n, side_box, params, &mut self.g, &mut self.grid, None);
        if f <= energy_tol {
            return (f, true);
        }

        let mut cur_iter = 0;
        while cur_iter < max_iters {
            if f <= energy_tol {
                return (f, true);
            }
            self.compute_direction();
            let mut gtd = 0.0;
            for j in 0..dim {
                gtd += self.g[j] * self.d[j];
            }
            if !gtd.is_finite() || gtd >= 0.0 {
                // Reset L-BFGS history and fall back to steepest descent
                self.s_hist.clear();
                self.y_hist.clear();
                self.rho_hist.clear();
                let mut gnorm2 = 0.0;
                for j in 0..dim {
                    self.d[j] = -self.g[j];
                    gnorm2 += self.g[j] * self.g[j];
                }
                gtd = -gnorm2;
                if gnorm2 < 1e-28 {
                    break;
                }
            }

            // Cap initial step so no square teleports unreasonably far
            let mut max_step_disp = 0.0f64;
            for j in 0..dim {
                let a = self.d[j].abs();
                if a > max_step_disp {
                    max_step_disp = a;
                }
            }
            let mut step = if max_step_disp > 0.5 {
                0.5 / max_step_disp
            } else {
                1.0
            };

            let c1 = 1e-4;
            let mut accepted = false;
            let mut f_new = f;
            for _ in 0..20 {
                for j in 0..dim {
                    self.x_new[j] = x[j] + step * self.d[j];
                }
                f_new = eval_energy_and_grad(
                    &self.x_new,
                    n,
                    side_box,
                    params,
                    &mut self.g_new,
                    &mut self.grid,
                    None,
                );
                if f_new.is_finite() && f_new <= f + c1 * step * gtd {
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            if !accepted {
                // Try one small steepest-descent nudge before quitting
                if !self.s_hist.is_empty() {
                    self.s_hist.clear();
                    self.y_hist.clear();
                    self.rho_hist.clear();
                    cur_iter += 1;
                    continue;
                }
                break;
            }

            let df = f - f_new;
            self.push_pair(x);
            x.copy_from_slice(&self.x_new);
            self.g.copy_from_slice(&self.g_new);
            f = f_new;
            cur_iter += 1;

            if cur_iter % 25 == 0 && f < 1e-8 {
                let p = Packing::from_vec(n, x);
                let (ov, wv) = max_violations(&p.squares, side_box, params.clearance);
                if ov <= 0.0 && wv <= 0.0 {
                    return (0.0, true);
                }
            }
            if df >= 0.0 && df < 1e-22 * (1.0 + f) {
                break;
            }
        }

        let p = Packing::from_vec(n, x);
        let (ov, wv) = max_violations(&p.squares, side_box, params.clearance);
        (f, ov <= 0.0 && wv <= 0.0)
    }

    /// Joint optimization of (x_i, y_i, theta_i, L) minimizing `E(X; L) + w_l * L`.
    /// Useful for aggressive compaction before fixed-L binary search squeeze.
    pub fn minimize_joint_l(
        &mut self,
        x: &mut [f64],
        n: usize,
        side_box: &mut f64,
        params: &EnergyParams,
        w_l: f64,
        max_iters: usize,
    ) -> f64 {
        let dim = 3 * n + 1;
        let mut z = Vec::with_capacity(dim);
        z.extend_from_slice(&x[..3 * n]);
        z.push(*side_box);
        self.reset(dim);

        let lb_l = (n as f64).sqrt();
        let mut dl = 0.0;
        let mut f = eval_energy_and_grad(
            &z[..3 * n],
            n,
            z[3 * n],
            params,
            &mut self.g[..3 * n],
            &mut self.grid,
            Some(&mut dl),
        ) + w_l * z[3 * n];
        self.g[3 * n] = dl + w_l;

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
                if gnorm2 < 1e-26 {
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
            let mut step = if max_disp > 0.3 { 0.3 / max_disp } else { 1.0 };

            let c1 = 1e-4;
            let mut accepted = false;
            let mut f_new = f;
            for _ in 0..18 {
                for j in 0..dim {
                    self.x_new[j] = z[j] + step * self.d[j];
                }
                if self.x_new[3 * n] < lb_l {
                    self.x_new[3 * n] = lb_l;
                }
                let mut dl_new = 0.0;
                f_new = eval_energy_and_grad(
                    &self.x_new[..3 * n],
                    n,
                    self.x_new[3 * n],
                    params,
                    &mut self.g_new[..3 * n],
                    &mut self.grid,
                    Some(&mut dl_new),
                ) + w_l * self.x_new[3 * n];
                self.g_new[3 * n] = dl_new + w_l;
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
            self.push_pair(&z);
            z.copy_from_slice(&self.x_new);
            self.g.copy_from_slice(&self.g_new);
            f = f_new;
            if df >= 0.0 && df < 1e-18 * (1.0 + f.abs()) {
                break;
            }
        }

        x[..3 * n].copy_from_slice(&z[..3 * n]);
        *side_box = z[3 * n];
        f
    }
}
