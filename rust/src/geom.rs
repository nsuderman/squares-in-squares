use crate::model::{Packing, Square};

/// Exact axis-aligned bounding side for a slice of unit squares (side = 1.0).
pub fn measure_side_raw(squares: &[Square]) -> f64 {
    if squares.is_empty() {
        return 0.0;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in squares {
        let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
        if s.x - r < min_x {
            min_x = s.x - r;
        }
        if s.x + r > max_x {
            max_x = s.x + r;
        }
        if s.y - r < min_y {
            min_y = s.y - r;
        }
        if s.y + r > max_y {
            max_y = s.y + r;
        }
    }
    (max_x - min_x).max(max_y - min_y)
}

#[inline]
pub fn measure_side(p: &Packing) -> f64 {
    measure_side_raw(&p.squares)
}

/// Exact bounding box (min_x, min_y, max_x, max_y).
pub fn bounding_box(squares: &[Square]) -> (f64, f64, f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in squares {
        let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
        min_x = min_x.min(s.x - r);
        max_x = max_x.max(s.x + r);
        min_y = min_y.min(s.y - r);
        max_y = max_y.max(s.y + r);
    }
    (min_x, min_y, max_x, max_y)
}

/// Exact SAT penetration depth between two squares of side `side`.
/// Positive => overlapping, <= 0 => separated (magnitude = separation gap).
#[inline]
pub fn sat_overlap_exact(a: Square, b: Square, side: f64) -> f64 {
    let h = 0.5 * side;
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    // Fast circular reject: max center-to-corner distance is side / sqrt(2)
    let max_d = side * std::f64::consts::SQRT_2;
    if dx * dx + dy * dy >= max_d * max_d + 1e-12 {
        return -1.0;
    }
    let (sa, ca) = a.angle.sin_cos();
    let (sb, cb) = b.angle.sin_cos();
    let dt = b.angle - a.angle;
    let (sdt, cdt) = dt.sin_cos();
    let hb = h * (cdt.abs() + sdt.abs());
    let limit = h + hb;

    let o0 = limit - (dx * ca + dy * sa).abs();
    let o1 = limit - (-dx * sa + dy * ca).abs();
    let o2 = limit - (dx * cb + dy * sb).abs();
    let o3 = limit - (-dx * sb + dy * cb).abs();
    o0.min(o1).min(o2.min(o3))
}

/// Spatial uniform grid broad-phase (cell size 1.5 >= sqrt(2) + margin).
pub struct SpatialGrid {
    cell_size: f64,
    inv_cell: f64,
    ox: f64,
    oy: f64,
    nx: usize,
    ny: usize,
    head: Vec<i32>,
    next: Vec<i32>,
}

impl SpatialGrid {
    pub fn new(cell_size: f64) -> Self {
        Self {
            cell_size,
            inv_cell: 1.0 / cell_size,
            ox: 0.0,
            oy: 0.0,
            nx: 0,
            ny: 0,
            head: Vec::new(),
            next: Vec::new(),
        }
    }

    pub fn build(&mut self, xs: &[f64], n: usize) {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n {
            let x = xs[3 * i];
            let y = xs[3 * i + 1];
            if x < min_x {
                min_x = x;
            }
            if x > max_x {
                max_x = x;
            }
            if y < min_y {
                min_y = y;
            }
            if y > max_y {
                max_y = y;
            }
        }
        // Guard against runaway coordinates causing giant grid allocation
        let span_x = (max_x - min_x).max(0.0);
        let span_y = (max_y - min_y).max(0.0);
        let mut eff_cell = self.cell_size;
        if (span_x / eff_cell) * (span_y / eff_cell) > 250_000.0 {
            eff_cell = ((span_x * span_y) / 100_000.0).sqrt().max(self.cell_size);
        }
        self.inv_cell = 1.0 / eff_cell;
        self.ox = min_x - eff_cell * 0.5;
        self.oy = min_y - eff_cell * 0.5;
        self.nx = (((max_x - self.ox) * self.inv_cell).floor() as isize + 2).max(1) as usize;
        self.ny = (((max_y - self.oy) * self.inv_cell).floor() as isize + 2).max(1) as usize;
        let ncells = self.nx * self.ny;
        self.head.clear();
        self.head.resize(ncells, -1);
        self.next.clear();
        self.next.resize(n, -1);
        for i in 0..n {
            let cx = (((xs[3 * i] - self.ox) * self.inv_cell).floor() as isize)
                .clamp(0, self.nx as isize - 1) as usize;
            let cy = (((xs[3 * i + 1] - self.oy) * self.inv_cell).floor() as isize)
                .clamp(0, self.ny as isize - 1) as usize;
            let idx = cy * self.nx + cx;
            self.next[i] = self.head[idx];
            self.head[idx] = i as i32;
        }
    }

    pub fn build_from_squares(&mut self, squares: &[Square]) {
        let mut flat = Vec::with_capacity(squares.len() * 3);
        for s in squares {
            flat.push(s.x);
            flat.push(s.y);
            flat.push(s.angle);
        }
        self.build(&flat, squares.len());
    }

    #[inline]
    pub fn cell_of(&self, x: f64, y: f64) -> (isize, isize) {
        let cx = ((x - self.ox) * self.inv_cell).floor() as isize;
        let cy = ((y - self.oy) * self.inv_cell).floor() as isize;
        (
            cx.clamp(0, self.nx as isize - 1),
            cy.clamp(0, self.ny as isize - 1),
        )
    }

    #[inline]
    pub fn for_each_pair<F: FnMut(usize, usize)>(&self, xs: &[f64], n: usize, mut f: F) {
        for i in 0..n {
            let (cx, cy) = self.cell_of(xs[3 * i], xs[3 * i + 1]);
            for dy in -1..=1 {
                let ny = cy + dy;
                if ny < 0 || ny >= self.ny as isize {
                    continue;
                }
                let row = ny as usize * self.nx;
                for dx in -1..=1 {
                    let nx = cx + dx;
                    if nx < 0 || nx >= self.nx as isize {
                        continue;
                    }
                    let mut j = self.head[row + nx as usize];
                    while j >= 0 {
                        let ju = j as usize;
                        if ju > i {
                            f(i, ju);
                        }
                        j = self.next[ju];
                    }
                }
            }
        }
    }
}

/// Check maximum pairwise overlap and maximum wall violation for side `1.0 + clearance` inside [0, L]^2.
pub fn max_violations(squares: &[Square], side_box: f64, clearance: f64) -> (f64, f64) {
    let n = squares.len();
    let eff_side = 1.0 + clearance;
    let mut flat = Vec::with_capacity(n * 3);
    let mut max_wall = 0.0f64;
    for s in squares {
        flat.push(s.x);
        flat.push(s.y);
        flat.push(s.angle);
        let r = 0.5 * eff_side * (s.angle.cos().abs() + s.angle.sin().abs());
        max_wall = max_wall
            .max(r - s.x)
            .max(s.x + r - side_box)
            .max(r - s.y)
            .max(s.y + r - side_box);
    }
    let mut grid = SpatialGrid::new(eff_side * std::f64::consts::SQRT_2 + 0.05);
    grid.build(&flat, n);
    let mut max_ov = 0.0f64;
    grid.for_each_pair(&flat, n, |i, j| {
        let ov = sat_overlap_exact(squares[i], squares[j], eff_side);
        if ov > max_ov {
            max_ov = ov;
        }
    });
    (max_ov, max_wall)
}

/// Exact max pairwise overlap using generous broad-phase (translation-invariant).
pub fn max_overlap(squares: &[Square], clearance: f64) -> f64 {
    let n = squares.len();
    let eff_side = 1.0 + clearance;
    let mut flat = Vec::with_capacity(n * 3);
    for s in squares {
        flat.push(s.x);
        flat.push(s.y);
        flat.push(s.angle);
    }
    let mut grid = SpatialGrid::new(eff_side * std::f64::consts::SQRT_2 + 0.05);
    grid.build(&flat, n);
    let mut max_ov = 0.0f64;
    grid.for_each_pair(&flat, n, |i, j| {
        let ov = sat_overlap_exact(squares[i], squares[j], eff_side);
        if ov > max_ov {
            max_ov = ov;
        }
    });
    max_ov
}

#[derive(Clone, Copy, Debug)]
pub struct EnergyParams {
    pub clearance: f64,
    pub eps_abs: f64,
    pub tau_smin: f64,
    pub wall_weight: f64,
    pub pair_weight: f64,
}

impl Default for EnergyParams {
    fn default() -> Self {
        Self {
            clearance: 1e-11,
            eps_abs: 1e-10,
            tau_smin: 1e-5,
            wall_weight: 2.0,
            pair_weight: 1.0,
        }
    }
}

#[inline]
fn sabs(z: f64, eps: f64) -> (f64, f64) {
    let r = (z * z + eps * eps).sqrt();
    (r, z / r)
}

/// Accumulate smooth C-infinity SAT overlap + wall energy and exact analytical gradient
/// for variables `[x0, y0, t0, ..., x_{n-1}, y_{n-1}, t_{n-1}]` inside `[0, side_box]^2`.
/// If `d_energy_dl` is Some, also accumulates `dE/dL` for joint-L compaction.
pub fn eval_energy_and_grad(
    v: &[f64],
    n: usize,
    side_box: f64,
    params: &EnergyParams,
    grad: &mut [f64],
    grid: &mut SpatialGrid,
    mut d_energy_dl: Option<&mut f64>,
) -> f64 {
    let eff_side = 1.0 + params.clearance;
    let h = 0.5 * eff_side;
    let eps = params.eps_abs;
    let tau = params.tau_smin;
    let inv_tau = 1.0 / tau;
    let ln4_tau = tau * 4.0f64.ln();
    let max_d = eff_side * std::f64::consts::SQRT_2 + 4.0 * eps + ln4_tau + 0.01;
    let max_d2 = max_d * max_d;

    for g in grad.iter_mut().take(3 * n) {
        *g = 0.0;
    }

    let mut energy = 0.0f64;

    // 1. Wall constraints in [0, side_box]^2 + cache sin/cos once per square
    let ww = params.wall_weight;
    let mut dl_acc = 0.0f64;
    let mut sin_c = Vec::with_capacity(n);
    let mut cos_c = Vec::with_capacity(n);
    for i in 0..n {
        let xi = v[3 * i];
        let yi = v[3 * i + 1];
        let ti = v[3 * i + 2];
        let (si, ci) = ti.sin_cos();
        sin_c.push(si);
        cos_c.push(ci);
        let (ac, dac) = sabs(ci, eps);
        let (asn, dasn) = sabs(si, eps);
        let r = h * (ac + asn);
        let dr_dt = h * (-dac * si + dasn * ci);

        let v0 = r - xi;
        if v0 > 0.0 {
            energy += 0.5 * ww * v0 * v0;
            let c = ww * v0;
            grad[3 * i] -= c;
            grad[3 * i + 2] += c * dr_dt;
        }
        let v1 = xi + r - side_box;
        if v1 > 0.0 {
            energy += 0.5 * ww * v1 * v1;
            let c = ww * v1;
            grad[3 * i] += c;
            grad[3 * i + 2] += c * dr_dt;
            dl_acc -= c;
        }
        let v2 = r - yi;
        if v2 > 0.0 {
            energy += 0.5 * ww * v2 * v2;
            let c = ww * v2;
            grad[3 * i + 1] -= c;
            grad[3 * i + 2] += c * dr_dt;
        }
        let v3 = yi + r - side_box;
        if v3 > 0.0 {
            energy += 0.5 * ww * v3 * v3;
            let c = ww * v3;
            grad[3 * i + 1] += c;
            grad[3 * i + 2] += c * dr_dt;
            dl_acc -= c;
        }
    }
    if let Some(ref mut dl) = d_energy_dl {
        **dl += dl_acc;
    }

    // 2. Pairwise smooth SAT overlap penalty
    grid.build(v, n);
    let pw = params.pair_weight;
    grid.for_each_pair(v, n, |i, j| {
        let xi = v[3 * i];
        let yi = v[3 * i + 1];
        let xj = v[3 * j];
        let yj = v[3 * j + 1];

        let dx = xj - xi;
        let dy = yj - yi;
        if dx * dx + dy * dy >= max_d2 {
            return;
        }

        let si = sin_c[i];
        let ci = cos_c[i];
        let sj = sin_c[j];
        let cj = cos_c[j];
        // sin(tj - ti) = sj*ci - cj*si, cos(tj - ti) = cj*ci + sj*si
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

        let o = [limit - ap0, limit - ap1, limit - ap2, limit - ap3];
        let m = o[0].min(o[1]).min(o[2].min(o[3]));

        // Shifted soft-min: m <= smin <= m + tau * ln(4)
        let e0 = (-(o[0] - m) * inv_tau).exp();
        let e1 = (-(o[1] - m) * inv_tau).exp();
        let e2 = (-(o[2] - m) * inv_tau).exp();
        let e3 = (-(o[3] - m) * inv_tau).exp();
        let esum = e0 + e1 + e2 + e3;
        let smin = m - tau * esum.ln() + ln4_tau;

        if smin <= 0.0 {
            return;
        }

        energy += 0.5 * pw * smin * smin;
        let scale = pw * smin / esum;
        let w0 = scale * e0;
        let w1 = scale * e1;
        let w2 = scale * e2;
        let w3 = scale * e3;

        // Shared dh_ddt term on all 4 axes
        let dh_total = (w0 + w1 + w2 + w3) * dh_ddt;
        let mut g_ti = -dh_total;
        let mut g_tj = dh_total;
        let mut g_dx = 0.0f64;
        let mut g_dy = 0.0f64;

        // Axis 0: u_i = (ci, si)
        let c0 = -w0 * dap0;
        g_dx += c0 * ci;
        g_dy += c0 * si;
        g_ti += c0 * (-dx * si + dy * ci);

        // Axis 1: v_i = (-si, ci)
        let c1 = -w1 * dap1;
        g_dx += c1 * (-si);
        g_dy += c1 * ci;
        g_ti += c1 * (-dx * ci - dy * si);

        // Axis 2: u_j = (cj, sj)
        let c2 = -w2 * dap2;
        g_dx += c2 * cj;
        g_dy += c2 * sj;
        g_tj += c2 * (-dx * sj + dy * cj);

        // Axis 3: v_j = (-sj, cj)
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

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_sat_basic() {
        let a = Square {
            x: 0.5,
            y: 0.5,
            angle: 0.0,
        };
        let b = Square {
            x: 1.5,
            y: 0.5,
            angle: 0.0,
        };
        assert!(sat_overlap_exact(a, b, 1.0).abs() < 1e-12);
        let c = Square {
            x: 1.2,
            y: 0.5,
            angle: 0.0,
        };
        assert!((sat_overlap_exact(a, c, 1.0) - 0.3).abs() < 1e-12);
        let d = Square {
            x: 1.0 + 0.5 * std::f64::consts::SQRT_2,
            y: 0.5,
            angle: std::f64::consts::FRAC_PI_4,
        };
        assert!(sat_overlap_exact(a, d, 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_gradient_finite_diff() {
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let n = 12;
        let side_box = 3.2;
        let mut v = Vec::with_capacity(3 * n);
        for _ in 0..n {
            v.push(rng.gen_range(0.1..side_box - 0.1));
            v.push(rng.gen_range(0.1..side_box - 0.1));
            v.push(rng.gen_range(-0.78..0.78));
        }
        let params = EnergyParams {
            clearance: 0.01,
            eps_abs: 1e-6,
            tau_smin: 1e-3,
            wall_weight: 2.0,
            pair_weight: 1.5,
        };
        let mut grad = vec![0.0; 3 * n];
        let mut grid = SpatialGrid::new(1.6);
        let e0 = eval_energy_and_grad(&v, n, side_box, &params, &mut grad, &mut grid, None);
        assert!(e0 > 0.0);

        let eps = 1e-7;
        let mut tmp_grad = vec![0.0; 3 * n];
        let mut max_rel = 0.0f64;
        for k in 0..3 * n {
            let orig = v[k];
            v[k] = orig + eps;
            let ep = eval_energy_and_grad(&v, n, side_box, &params, &mut tmp_grad, &mut grid, None);
            v[k] = orig - eps;
            let em = eval_energy_and_grad(&v, n, side_box, &params, &mut tmp_grad, &mut grid, None);
            v[k] = orig;
            let fd = (ep - em) / (2.0 * eps);
            let denom = fd.abs().max(grad[k].abs()).max(1e-6);
            let rel = (fd - grad[k]).abs() / denom;
            if rel > max_rel {
                max_rel = rel;
            }
        }
        assert!(
            max_rel < 1e-6,
            "gradient finite-diff mismatch: max_rel={}",
            max_rel
        );
    }

    #[test]
    fn test_dl_finite_diff() {
        let n = 4;
        let side_box = 1.8;
        let v = vec![
            0.4, 0.4, 0.1, 1.4, 0.4, 0.2, 0.4, 1.4, -0.15, 1.4, 1.4, 0.3,
        ];
        let params = EnergyParams::default();
        let mut grad = vec![0.0; 3 * n];
        let mut grid = SpatialGrid::new(1.6);
        let mut dl = 0.0;
        eval_energy_and_grad(&v, n, side_box, &params, &mut grad, &mut grid, Some(&mut dl));
        let eps = 1e-7;
        let ep = eval_energy_and_grad(&v, n, side_box + eps, &params, &mut grad, &mut grid, None);
        let em = eval_energy_and_grad(&v, n, side_box - eps, &params, &mut grad, &mut grid, None);
        let fd = (ep - em) / (2.0 * eps);
        let rel = (fd - dl).abs() / fd.abs().max(dl.abs()).max(1e-6);
        assert!(rel < 1e-6, "dE/dL mismatch: fd={} dl={} rel={}", fd, dl, rel);
    }
}
