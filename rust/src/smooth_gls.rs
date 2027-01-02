//! KKT-Guided Smooth-GLS solver (`f64`, Rayon-parallel).
//!
//! Upgrades `anneal gls` with:
//!   1. Exact rounded-square penetration & smooth corner normals (`r: 0.06 -> 0.0`),
//!      matching sharp `sat_overlap_exact` at `r = 0.0`.
//!   2. 4 KKT-guided cut modes driven by `slp::extract_force_graph` (arch-normal cut,
//!      anisotropic axis-relief shrink, arch L-pull-in with pre-warmed edge weights,
//!      and dominant-tilt seam cut).
//!   3. Collective escape moves: true 2-ring BFS single-square relocation, rigid
//!      multi-square cluster move (2..8 squares, translate + centroid rotate), and
//!      1D strip slide (4..10 squares).
//!   4. NPT-lite virial breathing when raw sharp overlap stalls across consecutive strikes.

use rayon::prelude::*;
use std::collections::HashSet;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
use std::path::Path;
use std::time::Instant;

use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use crate::slp::{extract_force_graph, ForceGraph};

/// Lightweight deterministic xorshift64 RNG (zero external deps).
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn f(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    #[inline]
    fn u(&mut self) -> f64 {
        2.0 * self.f() - 1.0
    }
    #[inline]
    fn idx(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

/// Wall half-extent for a unit square rounded with corner radius `r`.
#[inline]
pub fn rounded_half_extent(theta: f64, r: f64) -> f64 {
    let h = (0.5 - r).max(0.0);
    h * (theta.cos().abs() + theta.sin().abs()) + r
}

/// Closest point distance and unit normal from square `owner` (half-side `h`) to
/// the 4 corners of square `intr` (half-side `h`). Returns `(d_min, nx, ny)` where
/// `(nx, ny)` points from `owner` toward `intr`.
#[inline]
fn corners_to_box_dist(
    ox: f64,
    oy: f64,
    co: f64,
    so: f64,
    ix: f64,
    iy: f64,
    ci: f64,
    si: f64,
    h: f64,
) -> (f64, f64, f64) {
    let dx1 = h * (ci - si);
    let dy1 = h * (si + ci);
    let dx2 = h * (-ci - si);
    let dy2 = h * (-si + ci);
    let corners = [(dx1, dy1), (dx2, dy2), (-dx1, -dy1), (-dx2, -dy2)];
    let mut best_d2 = f64::INFINITY;
    let mut best_nx = 1.0;
    let mut best_ny = 0.0;
    for &(rx, ry) in &corners {
        let wx = ix + rx - ox;
        let wy = iy + ry - oy;
        let lx = wx * co + wy * so;
        let ly = -wx * so + wy * co;
        let cx = lx.clamp(-h, h);
        let cy = ly.clamp(-h, h);
        let ex = lx - cx;
        let ey = ly - cy;
        let d2 = ex * ex + ey * ey;
        if d2 < best_d2 {
            best_d2 = d2;
            let d = d2.sqrt();
            if d > 1e-14 {
                let ux = (ex * co - ey * so) / d;
                let uy = (ex * so + ey * co) / d;
                best_nx = ux;
                best_ny = uy;
            }
        }
    }
    (best_d2.sqrt(), best_nx, best_ny)
}

/// Exact penetration depth and separating normal `(p, ux, uy)` for two unit squares
/// rounded with corner radius `r >= 0.0`. `(ux, uy)` points from square `a` to `b`.
/// At `r == 0.0`, matches exact sharp SAT penetration (`sat_overlap_exact`).
#[inline]
pub fn rounded_pen_axis(
    ax: f64,
    ay: f64,
    at: f64,
    bx: f64,
    by: f64,
    bt: f64,
    r: f64,
) -> (f64, f64, f64) {
    let dx = bx - ax;
    let dy = by - ay;
    // Fast circular reject: unit square max corner radius is 1/sqrt(2)
    if dx * dx + dy * dy >= 2.02 {
        return (0.0, 0.0, 0.0);
    }
    let (sa, ca) = at.sin_cos();
    let (sb, cb) = bt.sin_cos();
    let h = (0.5 - r).max(0.0);
    let cdt = (cb * ca + sb * sa).abs();
    let sdt = (sb * ca - cb * sa).abs();
    let limit = h * (1.0 + cdt + sdt);

    let p0 = dx * ca + dy * sa;
    let p1 = -dx * sa + dy * ca;
    let p2 = dx * cb + dy * sb;
    let p3 = -dx * sb + dy * cb;

    let g0 = p0.abs() - limit;
    let g1 = p1.abs() - limit;
    let g2 = p2.abs() - limit;
    let g3 = p3.abs() - limit;

    let mut k_best = 0usize;
    let mut g_best = g0;
    if g1 > g_best {
        g_best = g1;
        k_best = 1;
    }
    if g2 > g_best {
        g_best = g2;
        k_best = 2;
    }
    if g3 > g_best {
        g_best = g3;
        k_best = 3;
    }

    if g_best <= 0.0 {
        let p = -g_best + 2.0 * r;
        let (ux, uy) = match k_best {
            0 => {
                let sgn = if p0 >= 0.0 { 1.0 } else { -1.0 };
                (sgn * ca, sgn * sa)
            }
            1 => {
                let sgn = if p1 >= 0.0 { 1.0 } else { -1.0 };
                (-sgn * sa, sgn * ca)
            }
            2 => {
                let sgn = if p2 >= 0.0 { 1.0 } else { -1.0 };
                (sgn * cb, sgn * sb)
            }
            _ => {
                let sgn = if p3 >= 0.0 { 1.0 } else { -1.0 };
                (-sgn * sb, sgn * cb)
            }
        };
        return (p, ux, uy);
    }

    if r <= 1e-14 || g_best >= 2.0 * r {
        return (0.0, 0.0, 0.0);
    }

    // Inner squares are separated by g_best < 2*r: compute exact vertex-to-box distance
    let (d1, n1x, n1y) = corners_to_box_dist(ax, ay, ca, sa, bx, by, cb, sb, h);
    let (d2, n2x, n2y) = corners_to_box_dist(bx, by, cb, sb, ax, ay, ca, sa, h);
    let (d_min, ux, uy) = if d1 <= d2 {
        (d1, n1x, n1y)
    } else {
        (d2, -n2x, -n2y)
    };
    if d_min < 2.0 * r {
        (2.0 * r - d_min, ux, uy)
    } else {
        (0.0, 0.0, 0.0)
    }
}

/// Normalize packing into `[0, s0]^2`.
fn normalize_to_box(p: &Packing) -> (Vec<f64>, f64) {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in &p.squares {
        let he = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
        min_x = min_x.min(s.x - he);
        min_y = min_y.min(s.y - he);
        max_x = max_x.max(s.x + he);
        max_y = max_y.max(s.y + he);
    }
    let s0 = (max_x - min_x).max(max_y - min_y);
    let mut x = Vec::with_capacity(3 * p.n);
    for s in &p.squares {
        x.push(s.x - min_x);
        x.push(s.y - min_y);
        x.push(normalize_angle(s.angle));
    }
    (x, s0)
}

/// Compute dominant tilt angle `theta_dom` over non-upright squares (`|norm(a)| > 2°`).
fn dominant_tilt(x: &[f64], n: usize) -> f64 {
    let mut s4 = 0.0f64;
    let mut c4 = 0.0f64;
    let mut cnt = 0usize;
    let tol = 2.0f64.to_radians();
    for i in 0..n {
        let a = normalize_angle(x[3 * i + 2]);
        if a.abs() > tol {
            s4 += (4.0 * a).sin();
            c4 += (4.0 * a).cos();
            cnt += 1;
        }
    }
    if cnt >= 4 && (s4 * s4 + c4 * c4) > 1e-6 {
        0.25 * s4.atan2(c4)
    } else {
        24.0f64.to_radians()
    }
}

struct SmoothGls {
    n: usize,
    s: f64,
    x: Vec<f64>,
    w: Vec<f32>,
    ww: Vec<f32>,
    cell: f64,
    nc: usize,
    grid: Vec<Vec<usize>>,
    at: Vec<usize>,
    // Reusable scratch buffers for momentum relaxation
    gr: Vec<f64>,
    vel: Vec<f64>,
    x_bak: Vec<f64>,
}

impl SmoothGls {
    fn new(n: usize, s: f64, x: Vec<f64>) -> Self {
        let cell = 1.5;
        let nc = ((s / cell).ceil() as usize).max(1);
        let mut g = Self {
            n,
            s,
            x,
            w: vec![1.0; n * n],
            ww: vec![1.0; n],
            cell,
            nc,
            grid: vec![Vec::new(); nc * nc],
            at: vec![0; n],
            gr: vec![0.0; 3 * n],
            vel: vec![0.0; 3 * n],
            x_bak: vec![0.0; 3 * n],
        };
        g.rebuild();
        g
    }

    #[inline]
    fn cell_of(&self, x: f64, y: f64) -> usize {
        let cx = ((x / self.cell).floor() as isize).clamp(0, self.nc as isize - 1) as usize;
        let cy = ((y / self.cell).floor() as isize).clamp(0, self.nc as isize - 1) as usize;
        cy * self.nc + cx
    }

    fn rebuild(&mut self) {
        let need_nc = ((self.s / self.cell).ceil() as usize).max(1);
        if need_nc != self.nc {
            self.nc = need_nc;
            self.grid = vec![Vec::new(); self.nc * self.nc];
        } else {
            for b in &mut self.grid {
                b.clear();
            }
        }
        for i in 0..self.n {
            let c = self.cell_of(self.x[3 * i], self.x[3 * i + 1]);
            self.at[i] = c;
            self.grid[c].push(i);
        }
    }

    #[inline]
    fn clamp_box(&mut self, s_new: f64) {
        self.s = s_new;
        for i in 0..self.n {
            let t = self.x[3 * i + 2];
            let he = 0.5 * (t.cos().abs() + t.sin().abs());
            let lo = he.min(0.5 * s_new);
            let hi = (s_new - he).max(lo);
            self.x[3 * i] = self.x[3 * i].clamp(lo, hi);
            self.x[3 * i + 1] = self.x[3 * i + 1].clamp(lo, hi);
        }
        self.rebuild();
    }

    #[inline]
    fn place(&mut self, i: usize, nx: f64, ny: f64, nt: f64) {
        let old_c = self.at[i];
        let new_c = self.cell_of(nx, ny);
        if old_c != new_c {
            if let Some(pos) = self.grid[old_c].iter().position(|&v| v == i) {
                self.grid[old_c].swap_remove(pos);
            }
            self.grid[new_c].push(i);
            self.at[i] = new_c;
        }
        self.x[3 * i] = nx;
        self.x[3 * i + 1] = ny;
        self.x[3 * i + 2] = nt;
    }

    #[inline]
    fn wall_pen(&self, x: f64, y: f64, t: f64, r: f64) -> f64 {
        let he = rounded_half_extent(t, r);
        let p0 = (he - x).max(0.0);
        let p1 = (x - (self.s - he)).max(0.0);
        let p2 = (he - y).max(0.0);
        let p3 = (y - (self.s - he)).max(0.0);
        p0.max(p1).max(p2).max(p3)
    }

    #[inline]
    fn wall_e2(&self, i: usize, x: f64, y: f64, t: f64, r: f64, weighted: bool) -> f64 {
        let he = rounded_half_extent(t, r);
        let p0 = (he - x).max(0.0);
        let p1 = (x - (self.s - he)).max(0.0);
        let p2 = (he - y).max(0.0);
        let p3 = (y - (self.s - he)).max(0.0);
        let wv = if weighted { self.ww[i] as f64 } else { 1.0 };
        wv * (p0 * p0 + p1 * p1 + p2 * p2 + p3 * p3)
    }

    fn sq_cost(&self, i: usize, x: f64, y: f64, t: f64, r: f64, weighted: bool) -> f64 {
        let mut tot = self.wall_e2(i, x, y, t, r, weighted);
        let nc = self.nc as isize;
        let c = self.cell_of(x, y);
        let cx = (c % self.nc) as isize;
        let cy = (c / self.nc) as isize;
        let n = self.n;
        for dy in -1..=1isize {
            let b = cy + dy;
            if b < 0 || b >= nc {
                continue;
            }
            for dx in -1..=1isize {
                let a = cx + dx;
                if a < 0 || a >= nc {
                    continue;
                }
                for &j in &self.grid[b as usize * self.nc + a as usize] {
                    if j == i {
                        continue;
                    }
                    let (p, _, _) =
                        rounded_pen_axis(x, y, t, self.x[3 * j], self.x[3 * j + 1], self.x[3 * j + 2], r);
                    if p > 0.0 {
                        let wv = if weighted { self.w[i * n + j] as f64 } else { 1.0 };
                        tot += wv * p * p;
                    }
                }
            }
        }
        tot
    }

    /// Total weighted squared energy (each pair counted once + walls).
    fn total_energy(&self, r: f64) -> f64 {
        let mut e = 0.0f64;
        let n = self.n;
        let nc = self.nc as isize;
        for i in 0..n {
            let (xi, yi, ti) = (self.x[3 * i], self.x[3 * i + 1], self.x[3 * i + 2]);
            e += self.wall_e2(i, xi, yi, ti, r, true);
            let c = self.at[i];
            let cx = (c % self.nc) as isize;
            let cy = (c / self.nc) as isize;
            for dy in -1..=1isize {
                let b = cy + dy;
                if b < 0 || b >= nc {
                    continue;
                }
                for dx in -1..=1isize {
                    let a = cx + dx;
                    if a < 0 || a >= nc {
                        continue;
                    }
                    for &j in &self.grid[b as usize * self.nc + a as usize] {
                        if j <= i {
                            continue;
                        }
                        let (p, _, _) = rounded_pen_axis(
                            xi,
                            yi,
                            ti,
                            self.x[3 * j],
                            self.x[3 * j + 1],
                            self.x[3 * j + 2],
                            r,
                        );
                        if p > 0.0 {
                            e += self.w[i * n + j] as f64 * p * p;
                        }
                    }
                }
            }
        }
        e
    }

    /// Raw sharp (`r = 0`) total overlap sum, max pair/wall overlap, and colliding indices.
    fn raw_sharp(&self) -> (f64, f64, Vec<usize>) {
        let n = self.n;
        let nc = self.nc as isize;
        let mut tot = 0.0f64;
        let mut mx = 0.0f64;
        let mut col_flag = vec![false; n];
        for i in 0..n {
            let (xi, yi, ti) = (self.x[3 * i], self.x[3 * i + 1], self.x[3 * i + 2]);
            let wp = self.wall_pen(xi, yi, ti, 0.0);
            if wp > 1e-12 {
                tot += wp;
                mx = mx.max(wp);
                col_flag[i] = true;
            }
            let c = self.at[i];
            let cx = (c % self.nc) as isize;
            let cy = (c / self.nc) as isize;
            for dy in -1..=1isize {
                let b = cy + dy;
                if b < 0 || b >= nc {
                    continue;
                }
                for dx in -1..=1isize {
                    let a = cx + dx;
                    if a < 0 || a >= nc {
                        continue;
                    }
                    for &j in &self.grid[b as usize * self.nc + a as usize] {
                        if j <= i {
                            continue;
                        }
                        let (p, _, _) = rounded_pen_axis(
                            xi,
                            yi,
                            ti,
                            self.x[3 * j],
                            self.x[3 * j + 1],
                            self.x[3 * j + 2],
                            0.0,
                        );
                        if p > 1e-12 {
                            tot += p;
                            mx = mx.max(p);
                            col_flag[i] = true;
                            col_flag[j] = true;
                        }
                    }
                }
            }
        }
        let col: Vec<usize> = (0..n).filter(|&i| col_flag[i]).collect();
        (tot, mx, col)
    }

    /// Heavy-ball momentum gradient descent with backtracking on rounded weighted energy.
    fn relax(&mut self, iters: usize, r: f64, eta: &mut f64) -> f64 {
        let n = self.n;
        let nc = self.nc as isize;
        let mut e = self.total_energy(r);
        self.vel.fill(0.0);
        for _ in 0..iters {
            if e < 1e-24 {
                break;
            }
            self.gr.fill(0.0);
            let mut active = vec![false; n];
            for i in 0..n {
                let (xi, yi, ti) = (self.x[3 * i], self.x[3 * i + 1], self.x[3 * i + 2]);
                let he = rounded_half_extent(ti, r);
                let wv = self.ww[i] as f64;
                let pl = (he - xi).max(0.0);
                let pr = (xi - (self.s - he)).max(0.0);
                let pb = (he - yi).max(0.0);
                let pt = (yi - (self.s - he)).max(0.0);
                if pl + pr + pb + pt > 0.0 {
                    self.gr[3 * i] += 2.0 * wv * (-pl + pr);
                    self.gr[3 * i + 1] += 2.0 * wv * (-pb + pt);
                    active[i] = true;
                }
                let c = self.at[i];
                let cx = (c % self.nc) as isize;
                let cy = (c / self.nc) as isize;
                for dy in -1..=1isize {
                    let b = cy + dy;
                    if b < 0 || b >= nc {
                        continue;
                    }
                    for dx in -1..=1isize {
                        let a = cx + dx;
                        if a < 0 || a >= nc {
                            continue;
                        }
                        for &j in &self.grid[b as usize * self.nc + a as usize] {
                            if j <= i {
                                continue;
                            }
                            let (p, ux, uy) = rounded_pen_axis(
                                xi,
                                yi,
                                ti,
                                self.x[3 * j],
                                self.x[3 * j + 1],
                                self.x[3 * j + 2],
                                r,
                            );
                            if p > 0.0 {
                                let f = 2.0 * self.w[i * n + j] as f64 * p;
                                self.gr[3 * i] += f * ux;
                                self.gr[3 * i + 1] += f * uy;
                                self.gr[3 * j] -= f * ux;
                                self.gr[3 * j + 1] -= f * uy;
                                active[i] = true;
                                active[j] = true;
                            }
                        }
                    }
                }
            }
            // Central-difference rotation gradient only on active squares
            let dt = 1e-6;
            for i in 0..n {
                if !active[i] {
                    continue;
                }
                let (xi, yi, ti) = (self.x[3 * i], self.x[3 * i + 1], self.x[3 * i + 2]);
                let ep = self.sq_cost(i, xi, yi, ti + dt, r, true);
                let em = self.sq_cost(i, xi, yi, ti - dt, r, true);
                self.gr[3 * i + 2] = (ep - em) / (2.0 * dt);
            }

            self.x_bak.copy_from_slice(&self.x);
            let mut accepted = false;
            for _ in 0..14 {
                for k in 0..3 * n {
                    let v = 0.35 * self.vel[k] - *eta * self.gr[k];
                    self.x[k] = self.x_bak[k] + v;
                }
                self.rebuild();
                let e1 = self.total_energy(r);
                if e1.is_finite() && e1 < e {
                    for k in 0..3 * n {
                        self.vel[k] = self.x[k] - self.x_bak[k];
                    }
                    e = e1;
                    *eta = (*eta * 1.15).min(0.6);
                    accepted = true;
                    break;
                }
                self.vel.fill(0.0);
                *eta *= 0.5;
                if *eta < 1e-8 {
                    break;
                }
            }
            if !accepted {
                self.x.copy_from_slice(&self.x_bak);
                self.rebuild();
                *eta = 0.05;
                break;
            }
        }
        e
    }

    fn bump(&mut self) {
        let n = self.n;
        let nc = self.nc as isize;
        let mut pairs = Vec::new();
        let mut walls = Vec::new();
        let mut mx = 0.0f64;
        for i in 0..n {
            let (xi, yi, ti) = (self.x[3 * i], self.x[3 * i + 1], self.x[3 * i + 2]);
            let wp = self.wall_pen(xi, yi, ti, 0.0);
            if wp > 1e-12 {
                walls.push((i, wp));
                mx = mx.max(wp);
            }
            let c = self.at[i];
            let cx = (c % self.nc) as isize;
            let cy = (c / self.nc) as isize;
            for dy in -1..=1isize {
                let b = cy + dy;
                if b < 0 || b >= nc {
                    continue;
                }
                for dx in -1..=1isize {
                    let a = cx + dx;
                    if a < 0 || a >= nc {
                        continue;
                    }
                    for &j in &self.grid[b as usize * self.nc + a as usize] {
                        if j <= i {
                            continue;
                        }
                        let (p, _, _) = rounded_pen_axis(
                            xi,
                            yi,
                            ti,
                            self.x[3 * j],
                            self.x[3 * j + 1],
                            self.x[3 * j + 2],
                            0.0,
                        );
                        if p > 1e-12 {
                            pairs.push((i, j, p));
                            mx = mx.max(p);
                        }
                    }
                }
            }
        }
        if mx <= 1e-14 {
            return;
        }
        for v in &mut self.w {
            *v = (*v * 0.95).max(1.0);
        }
        for v in &mut self.ww {
            *v = (*v * 0.95).max(1.0);
        }
        for (i, j, p) in pairs {
            let f = ((1.2 + 0.8 * p / mx) / 0.95) as f32;
            let v = (self.w[i * n + j] * f).clamp(1.0, 200.0);
            self.w[i * n + j] = v;
            self.w[j * n + i] = v;
        }
        for (i, p) in walls {
            let f = ((1.2 + 0.8 * p / mx) / 0.95) as f32;
            self.ww[i] = (self.ww[i] * f).clamp(1.0, 200.0);
        }
    }

    fn move_item(&mut self, i: usize, r: f64, rng: &mut Rng, ng: usize, nl: usize) {
        let (x0, y0, t0) = (self.x[3 * i], self.x[3 * i + 1], self.x[3 * i + 2]);
        let mut best = (self.sq_cost(i, x0, y0, t0, r, true), x0, y0, t0);
        if best.0 <= 1e-24 {
            return;
        }
        let lo = 0.5;
        let hi = (self.s - 0.5).max(lo);
        for k in 0..(ng + nl) {
            let (x, y, t) = if k < ng {
                (lo + rng.f() * (hi - lo), lo + rng.f() * (hi - lo), rng.f() * FRAC_PI_2)
            } else {
                let sc = [0.25, 0.09, 0.025][k % 3];
                (x0 + sc * rng.u(), y0 + sc * rng.u(), t0 + 0.5 * sc * rng.u())
            };
            let c = self.sq_cost(i, x, y, t, r, true);
            if c < best.0 {
                best = (c, x, y, t);
            }
        }
        let (mut c, mut x, mut y, mut t) = best;
        let mut st = 0.04;
        let mut evals = 0usize;
        while st > 1e-6 && c > 0.0 && evals < 72 {
            let mut imp = false;
            for &(dx, dy, dt) in &[
                (st, 0.0, 0.0),
                (-st, 0.0, 0.0),
                (0.0, st, 0.0),
                (0.0, -st, 0.0),
                (0.0, 0.0, st),
                (0.0, 0.0, -st),
            ] {
                let cc = self.sq_cost(i, x + dx, y + dy, t + dt, r, true);
                evals += 1;
                if cc < c {
                    c = cc;
                    x += dx;
                    y += dy;
                    t += dt;
                    imp = true;
                    break;
                }
            }
            if !imp {
                st *= 0.5;
            }
        }
        self.place(i, x, y, t);
    }

    /// Weighted overlap of a rigid cluster vs external squares + walls.
    fn cluster_ext_energy(&self, cluster: &[usize], in_cl: &[bool], poses: &[(f64, f64, f64)], r: f64) -> f64 {
        let mut tot = 0.0f64;
        let n = self.n;
        let nc = self.nc as isize;
        for (&i, &(xi, yi, ti)) in cluster.iter().zip(poses.iter()) {
            tot += self.wall_e2(i, xi, yi, ti, r, true);
            let c = self.cell_of(xi, yi);
            let cx = (c % self.nc) as isize;
            let cy = (c / self.nc) as isize;
            for dy in -1..=1isize {
                let b = cy + dy;
                if b < 0 || b >= nc {
                    continue;
                }
                for dx in -1..=1isize {
                    let a = cx + dx;
                    if a < 0 || a >= nc {
                        continue;
                    }
                    for &j in &self.grid[b as usize * self.nc + a as usize] {
                        if in_cl[j] {
                            continue;
                        }
                        let (p, _, _) = rounded_pen_axis(
                            xi,
                            yi,
                            ti,
                            self.x[3 * j],
                            self.x[3 * j + 1],
                            self.x[3 * j + 2],
                            r,
                        );
                        if p > 0.0 {
                            tot += self.w[i * n + j] as f64 * p * p;
                        }
                    }
                }
            }
        }
        tot
    }

    /// Try rigid translation + centroid rotation of a 2..8 square orientation-coherent cluster.
    fn rigid_cluster_move(&mut self, seed_i: usize, r: f64, rng: &mut Rng) -> bool {
        let n = self.n;
        let nc = self.nc as isize;
        let t_seed = normalize_angle(self.x[3 * seed_i + 2]);
        let ang_tol = 10.0f64.to_radians();
        let target_sz = 2 + rng.idx(7); // 2..=8
        let mut cluster = vec![seed_i];
        let mut in_cl = vec![false; n];
        in_cl[seed_i] = true;
        let mut head = 0usize;
        while head < cluster.len() && cluster.len() < target_sz {
            let u = cluster[head];
            head += 1;
            let (ux, uy) = (self.x[3 * u], self.x[3 * u + 1]);
            let c = self.at[u];
            let cx = (c % self.nc) as isize;
            let cy = (c / self.nc) as isize;
            for dy in -1..=1isize {
                let b = cy + dy;
                if b < 0 || b >= nc {
                    continue;
                }
                for dx in -1..=1isize {
                    let a = cx + dx;
                    if a < 0 || a >= nc {
                        continue;
                    }
                    for &v in &self.grid[b as usize * self.nc + a as usize] {
                        if in_cl[v] || cluster.len() >= target_sz {
                            continue;
                        }
                        let d2 = (self.x[3 * v] - ux).powi(2) + (self.x[3 * v + 1] - uy).powi(2);
                        let da = normalize_angle(self.x[3 * v + 2] - t_seed).abs();
                        if d2 < 1.35 * 1.35 && da < ang_tol {
                            in_cl[v] = true;
                            cluster.push(v);
                        }
                    }
                }
            }
        }
        if cluster.len() < 2 {
            return false;
        }
        self.apply_rigid_trials(&cluster, &in_cl, r, true)
    }

    /// Try 1D rigid strip slide along `dir_ang` on 4..10 collinear squares.
    fn strip_slide_move(&mut self, seed_i: usize, dir_ang: f64, r: f64) -> bool {
        let n = self.n;
        let (sd, cd) = dir_ang.sin_cos();
        let (ux, uy) = (cd, sd); // unit direction vector
        let (nx, ny) = (-sd, cd); // perpendicular
        let sx = self.x[3 * seed_i];
        let sy = self.x[3 * seed_i + 1];
        let v0 = sx * nx + sy * ny;
        let u0 = sx * ux + sy * uy;
        let mut cands: Vec<(f64, usize)> = Vec::new();
        for j in 0..n {
            let xj = self.x[3 * j];
            let yj = self.x[3 * j + 1];
            let dv = (xj * nx + yj * ny - v0).abs();
            let du = (xj * ux + yj * uy - u0).abs();
            if dv <= 0.45 && du <= 5.5 {
                cands.push((du, j));
            }
        }
        cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        cands.truncate(10);
        if cands.len() < 4 {
            return false;
        }
        let cluster: Vec<usize> = cands.into_iter().map(|(_, j)| j).collect();
        let mut in_cl = vec![false; n];
        for &j in &cluster {
            in_cl[j] = true;
        }
        let base_poses: Vec<(f64, f64, f64)> = cluster
            .iter()
            .map(|&j| (self.x[3 * j], self.x[3 * j + 1], self.x[3 * j + 2]))
            .collect();
        let e0 = self.cluster_ext_energy(&cluster, &in_cl, &base_poses, r);
        if e0 <= 1e-24 {
            return false;
        }
        let mut best_e = e0;
        let mut best_poses: Option<Vec<(f64, f64, f64)>> = None;
        for &step in &[0.015, -0.015, 0.04, -0.04, 0.10, -0.10, 0.18, -0.18] {
            let trial: Vec<(f64, f64, f64)> = base_poses
                .iter()
                .map(|&(px, py, pt)| (px + step * ux, py + step * uy, pt))
                .collect();
            let e1 = self.cluster_ext_energy(&cluster, &in_cl, &trial, r);
            if e1 + 1e-18 < best_e {
                best_e = e1;
                best_poses = Some(trial);
            }
        }
        if let Some(poses) = best_poses {
            for (&j, &(px, py, pt)) in cluster.iter().zip(poses.iter()) {
                self.place(j, px, py, pt);
            }
            true
        } else {
            false
        }
    }

    fn apply_rigid_trials(&mut self, cluster: &[usize], in_cl: &[bool], r: f64, allow_rot: bool) -> bool {
        let base_poses: Vec<(f64, f64, f64)> = cluster
            .iter()
            .map(|&j| (self.x[3 * j], self.x[3 * j + 1], self.x[3 * j + 2]))
            .collect();
        let e0 = self.cluster_ext_energy(cluster, in_cl, &base_poses, r);
        if e0 <= 1e-24 {
            return false;
        }
        // Compute centroid + net external repulsive force direction
        let inv_m = 1.0 / (cluster.len() as f64);
        let cx = base_poses.iter().map(|p| p.0).sum::<f64>() * inv_m;
        let cy = base_poses.iter().map(|p| p.1).sum::<f64>() * inv_m;
        let mut fx = 0.0f64;
        let mut fy = 0.0f64;
        let nc = self.nc as isize;
        let n = self.n;
        for (&i, &(xi, yi, ti)) in cluster.iter().zip(base_poses.iter()) {
            let he = rounded_half_extent(ti, r);
            fx += (he - xi).max(0.0) - (xi - (self.s - he)).max(0.0);
            fy += (he - yi).max(0.0) - (yi - (self.s - he)).max(0.0);
            let c = self.cell_of(xi, yi);
            let gx = (c % self.nc) as isize;
            let gy = (c / self.nc) as isize;
            for dy in -1..=1isize {
                let b = gy + dy;
                if b < 0 || b >= nc {
                    continue;
                }
                for dx in -1..=1isize {
                    let a = gx + dx;
                    if a < 0 || a >= nc {
                        continue;
                    }
                    for &j in &self.grid[b as usize * self.nc + a as usize] {
                        if in_cl[j] {
                            continue;
                        }
                        let (p, ux, uy) = rounded_pen_axis(
                            xi,
                            yi,
                            ti,
                            self.x[3 * j],
                            self.x[3 * j + 1],
                            self.x[3 * j + 2],
                            r,
                        );
                        if p > 0.0 {
                            let wv = self.w[i * n + j] as f64 * p;
                            fx -= wv * ux;
                            fy -= wv * uy;
                        }
                    }
                }
            }
        }

        let mut best_e = e0;
        let mut best_poses: Option<Vec<(f64, f64, f64)>> = None;

        // 1) Axis translations + net repulsive push
        let mut trans: Vec<(f64, f64)> = Vec::with_capacity(16);
        for &d in &[0.015, 0.05, 0.12] {
            trans.push((d, 0.0));
            trans.push((-d, 0.0));
            trans.push((0.0, d));
            trans.push((0.0, -d));
        }
        let fnorm = (fx * fx + fy * fy).sqrt();
        if fnorm > 1e-12 {
            let ux = fx / fnorm;
            let uy = fy / fnorm;
            for &d in &[0.015, 0.05, 0.12] {
                trans.push((d * ux, d * uy));
            }
        }
        for (dx, dy) in trans {
            let trial: Vec<(f64, f64, f64)> = base_poses
                .iter()
                .map(|&(px, py, pt)| (px + dx, py + dy, pt))
                .collect();
            let e1 = self.cluster_ext_energy(cluster, in_cl, &trial, r);
            if e1 + 1e-18 < best_e {
                best_e = e1;
                best_poses = Some(trial);
            }
        }

        // 2) Rigid centroid rotations
        if allow_rot {
            for &deg in &[0.5f64, -0.5, 1.5, -1.5, 3.0, -3.0, 5.0, -5.0] {
                let dt = deg.to_radians();
                let (st, ct) = dt.sin_cos();
                let trial: Vec<(f64, f64, f64)> = base_poses
                    .iter()
                    .map(|&(px, py, pt)| {
                        let rx = px - cx;
                        let ry = py - cy;
                        (cx + rx * ct - ry * st, cy + rx * st + ry * ct, pt + dt)
                    })
                    .collect();
                let e1 = self.cluster_ext_energy(cluster, in_cl, &trial, r);
                if e1 + 1e-18 < best_e {
                    best_e = e1;
                    best_poses = Some(trial);
                }
            }
        }

        if let Some(poses) = best_poses {
            for (&j, &(px, py, pt)) in cluster.iter().zip(poses.iter()) {
                self.place(j, px, py, pt);
            }
            true
        } else {
            false
        }
    }
}

/// Apply one of the 4 KKT-guided cut modes to initial coordinates `x0` in `[0, s0]^2`.
fn apply_kkt_cut(
    x0: &[f64],
    n: usize,
    s0: f64,
    shrink: f64,
    mode: u32,
    seed: u64,
    fg: &ForceGraph,
    top_loaded: &[usize],
    theta_dom: f64,
) -> (Vec<f64>, Vec<f32>, f64) {
    let mut rng = Rng::new(seed);
    let s_tgt = s0 * (1.0 - shrink);
    let d = s0 - s_tgt;
    let mut x = x0.to_vec();
    let mut w_init = vec![1.0f32; n * n];
    let hub_k = top_loaded.len().clamp(1, 8);
    let hub = top_loaded[rng.idx(hub_k)];
    let hx = x0[3 * hub];
    let hy = x0[3 * hub + 1];

    match mode {
        0 => {
            // KKT Arch-Normal Cut: cut through a top-loaded hub perpendicular to dominant pinning axis
            let ax = if fg.fx >= fg.fy { 0 } else { 1 };
            let other = 1 - ax;
            let cut = (if ax == 0 { hx } else { hy }).clamp(0.1 * s0, 0.9 * s0);
            let sc = s_tgt / s0;
            for i in 0..n {
                if x[3 * i + ax] > cut {
                    x[3 * i + ax] -= d;
                }
                x[3 * i + other] *= sc;
            }
        }
        1 => {
            // KKT Anisotropic Axis-Relief Shrink: shrink pinned axis 1.4*d, unpinned axis 0.3*d
            let pin_ax = if fg.fx >= fg.fy { 0 } else { 1 };
            let rel_ax = 1 - pin_ax;
            let d_pin = (1.4 * d).min(0.45 * s0);
            let cut_pin = (if pin_ax == 0 { hx } else { hy }).clamp(0.1 * s0, 0.9 * s0);
            let cut_rel = (0.2 + 0.6 * rng.f()) * s0;
            let d_rel = 0.3 * d;
            for i in 0..n {
                if x[3 * i + pin_ax] > cut_pin {
                    x[3 * i + pin_ax] -= d_pin;
                }
                if x[3 * i + rel_ax] > cut_rel {
                    x[3 * i + rel_ax] -= d_rel;
                }
            }
        }
        2 => {
            // KKT Pre-Weighted Arch Pull-In: L-pull centered on loaded arch + pre-warm KKT pair weights
            let cx = hx.clamp(0.15 * s0, 0.85 * s0);
            let cy = hy.clamp(0.15 * s0, 0.85 * s0);
            for i in 0..n {
                if x[3 * i] > cx {
                    x[3 * i] -= d;
                }
                if x[3 * i + 1] > cy {
                    x[3 * i + 1] -= d;
                }
            }
            let max_lam = fg.edges.first().map(|e| e.2).unwrap_or(0.0);
            if max_lam > 1e-12 {
                for &(a, b, lam) in &fg.edges {
                    let wv = (1.0 + 2.5 * (lam / max_lam)) as f32;
                    w_init[a * n + b] = wv;
                    w_init[b * n + a] = wv;
                }
            }
        }
        _ => {
            // Dominant-Tilt Seam Cut along theta_dom or theta_dom + 90 deg near loaded hub
            let ang = if rng.idx(2) == 0 {
                theta_dom
            } else {
                theta_dom + FRAC_PI_2
            };
            let (sa, ca) = ang.sin_cos();
            let cut = hx * ca + hy * sa;
            for i in 0..n {
                let u = x[3 * i] * ca + x[3 * i + 1] * sa;
                if u > cut {
                    x[3 * i] -= d * ca;
                    x[3 * i + 1] -= d * sa;
                }
            }
        }
    }
    // Clamp strictly inside [0, s_tgt]^2
    for i in 0..n {
        let he = 0.5 * (x[3 * i + 2].cos().abs() + x[3 * i + 2].sin().abs());
        let lo = he.min(0.5 * s_tgt);
        let hi = (s_tgt - he).max(lo);
        x[3 * i] = x[3 * i].clamp(lo, hi);
        x[3 * i + 1] = x[3 * i + 1].clamp(lo, hi);
    }
    (x, w_init, s_tgt)
}

#[derive(Clone)]
struct ReplicaResult {
    mode: u32,
    shrink: f64,
    ov0: f64,
    best_ov: f64,
    best_max_ov: f64,
    strikes: usize,
    passes: usize,
    best_x: Vec<f64>,
}

#[allow(clippy::too_many_arguments)]
fn run_one_replica(
    n: usize,
    x0: &[f64],
    s0: f64,
    fg: &ForceGraph,
    top_loaded: &[usize],
    theta_dom: f64,
    mode: u32,
    shrink: f64,
    ms: u64,
    seed: u64,
) -> ReplicaResult {
    let mut rng = Rng::new(seed);
    let (x_cut, w_init, s_tgt) = apply_kkt_cut(x0, n, s0, shrink, mode, seed, fg, top_loaded, theta_dom);
    let mut g = SmoothGls::new(n, s_tgt, x_cut);
    g.w = w_init;
    let (ov0, mx0, mut col) = g.raw_sharp();
    let mut best_ov = ov0;
    let mut best_max_ov = mx0;
    let mut best_x = g.x.clone();

    let t0 = Instant::now();
    let budget_s = (ms as f64) * 1e-3;
    let mut eta = 0.05f64;
    let mut passes = 0usize;
    let mut strikes = 0usize;
    let mut stale = 0usize;
    let mut strikes_since_best = 0usize;
    let mut ref_ov = ov0;
    let siters = 6usize;
    let r0 = 0.025f64;

    while best_ov > 1e-12 && t0.elapsed().as_secs_f64() < budget_s {
        let frac = (t0.elapsed().as_secs_f64() / budget_s).clamp(0.0, 1.0);
        let r = if frac < 0.40 {
            r0 * (1.0 - frac / 0.40)
        } else {
            0.0
        };

        // 1) Momentum gradient relaxation on rounded energy
        g.relax(24, r, &mut eta);

        // 2) Shuffle colliding squares & single-square best-hole moves
        for k in (1..col.len()).rev() {
            let j = rng.idx(k + 1);
            col.swap(k, j);
        }
        for &i in &col {
            g.move_item(i, r, &mut rng, 32, 20);
        }

        // 3) True 2-ring BFS neighbor local moves
        if !col.is_empty() {
            let mut seen = vec![false; n];
            let mut frontier = col.clone();
            for &i in &frontier {
                seen[i] = true;
            }
            let mut nb = Vec::new();
            let nc = g.nc as isize;
            for _ in 0..2 {
                let mut next_f = Vec::new();
                for &i in &frontier {
                    let c = g.at[i];
                    let cx = (c % g.nc) as isize;
                    let cy = (c / g.nc) as isize;
                    for dy in -1..=1isize {
                        let b = cy + dy;
                        if b < 0 || b >= nc {
                            continue;
                        }
                        for dx in -1..=1isize {
                            let a = cx + dx;
                            if a < 0 || a >= nc {
                                continue;
                            }
                            for &j in &g.grid[b as usize * g.nc + a as usize] {
                                if !seen[j] {
                                    seen[j] = true;
                                    nb.push(j);
                                    next_f.push(j);
                                }
                            }
                        }
                    }
                }
                if next_f.is_empty() {
                    break;
                }
                frontier = next_f;
            }
            for &j in &nb {
                g.move_item(j, r, &mut rng, 0, 16);
            }
        }

        // 4) Rigid multi-square cluster moves (up to 6 colliding seeds)
        let n_cl = col.len().min(6);
        for &seed_i in &col[..n_cl] {
            g.rigid_cluster_move(seed_i, r, &mut rng);
        }

        // 5) 1D Strip slides (up to 4 colliding seeds)
        let n_st = col.len().min(4);
        let strip_dir = if rng.idx(2) == 0 {
            theta_dom
        } else if fg.fx >= fg.fy {
            0.0
        } else {
            FRAC_PI_2
        };
        for &seed_i in &col[..n_st] {
            g.strip_slide_move(seed_i, strip_dir, r);
        }

        passes += 1;
        let (cur_ov, cur_mx, cur_col) = g.raw_sharp();
        col = cur_col;
        if cur_ov < best_ov {
            best_ov = cur_ov;
            best_max_ov = cur_mx;
            best_x = g.x.clone();
            strikes_since_best = 0;
        }
        if cur_ov < 0.99 * ref_ov {
            ref_ov = cur_ov;
            stale = 0;
        } else {
            stale += 1;
        }
        if stale >= siters {
            g.bump();
            strikes += 1;
            strikes_since_best += 1;
            stale = 0;
            ref_ov = cur_ov;
            // NPT-lite virial breathing every 3 stalled strikes
            if strikes_since_best >= 3 && t0.elapsed().as_secs_f64() < budget_s * 0.90 {
                strikes_since_best = 0;
                let s_breathe = s_tgt * 1.0015;
                g.s = s_breathe;
                g.rebuild();
                let r_b = r.max(0.025);
                for _ in 0..2 {
                    g.relax(18, r_b, &mut eta);
                    for &seed_i in col.iter().take(6) {
                        g.rigid_cluster_move(seed_i, r_b, &mut rng);
                    }
                    for &i in col.iter().take(16) {
                        g.move_item(i, r_b, &mut rng, 16, 12);
                    }
                }
                g.clamp_box(s_tgt);
                let (post_ov, post_mx, post_col) = g.raw_sharp();
                col = post_col;
                if post_ov < best_ov {
                    best_ov = post_ov;
                    best_max_ov = post_mx;
                    best_x = g.x.clone();
                }
                ref_ov = post_ov;
            }
        }
    }

    ReplicaResult {
        mode,
        shrink,
        ov0,
        best_ov,
        best_max_ov,
        strikes,
        passes,
        best_x,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_smooth_gls(
    store_dir: &Path,
    ns: &[usize],
    replicas: usize,
    shrinks: &[f64],
    ms: u64,
    top_k: usize,
    threads: usize,
    base_seed: u64,
    out_jsonl: &Path,
) -> Result<(), String> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build_global()
        .ok();
    let t_all = Instant::now();
    let mut total_emitted = 0usize;

    // Load packings and compute ForceGraph upfront in parallel
    let loaded: Vec<(usize, Vec<f64>, f64, ForceGraph, Vec<usize>, f64)> = ns
        .par_iter()
        .filter_map(|&n| {
            let (p, _l_str) = Packing::load_from_store_dir(store_dir, n).ok()?;
            let (x0, s0) = normalize_to_box(&p);
            let fg = extract_force_graph(&p, 0.0).unwrap_or_else(|| ForceGraph {
                forces: vec![1.0; n],
                fx: 0.5,
                fy: 0.5,
                edges: Vec::new(),
            });
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| {
                fg.forces[b]
                    .partial_cmp(&fg.forces[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            order.truncate(12);
            let theta_dom = dominant_tilt(&x0, n);
            Some((n, x0, s0, fg, order, theta_dom))
        })
        .collect();

    // Build flat task list across all (puzzle, replica) pairs
    let mut tasks: Vec<(usize, usize, u32, f64, u64)> = Vec::with_capacity(loaded.len() * replicas);
    for (p_idx, item) in loaded.iter().enumerate() {
        let n = item.0;
        for r_idx in 0..replicas {
            let mode = (r_idx % 4) as u32;
            let sh = shrinks[(r_idx / 4) % shrinks.len()];
            let seed = base_seed
                .wrapping_add((n as u64).wrapping_mul(1009))
                .wrapping_add((r_idx as u64).wrapping_mul(97))
                .wrapping_add((p_idx as u64).wrapping_mul(13));
            tasks.push((p_idx, r_idx, mode, sh, seed));
        }
    }

    let results: Vec<(usize, ReplicaResult)> = tasks
        .par_iter()
        .map(|&(p_idx, _, mode, sh, seed)| {
            let (n, ref x0, s0, ref fg, ref top_loaded, theta_dom) = loaded[p_idx];
            let res = run_one_replica(n, x0, s0, fg, top_loaded, theta_dom, mode, sh, ms, seed);
            (p_idx, res)
        })
        .collect();

    // Group per puzzle, keep top_k diverse lowest-raw-overlap candidates (< 0.08)
    let mut by_puzzle: Vec<Vec<ReplicaResult>> = vec![Vec::new(); loaded.len()];
    for (p_idx, res) in results {
        by_puzzle[p_idx].push(res);
    }

    // Truncate/create output JSONL cleanly
    if let Some(parent) = out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(out_jsonl, "").map_err(|e| e.to_string())?;

    for (p_idx, mut reps) in by_puzzle.into_iter().enumerate() {
        let (n, _, s0, ref fg, _, theta_dom) = loaded[p_idx];
        reps.sort_by(|a, b| {
            a.best_ov
                .partial_cmp(&b.best_ov)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let ov0_best = reps.iter().map(|r| r.ov0).fold(f64::INFINITY, f64::min);
        let best_ov = reps.first().map(|r| r.best_ov).unwrap_or(f64::INFINITY);
        let best_mx = reps.first().map(|r| r.best_max_ov).unwrap_or(f64::INFINITY);
        let best_p = reps.first().map(|r| r.passes).unwrap_or(0);
        let best_st = reps.first().map(|r| r.strikes).unwrap_or(0);
        let mut seen_keys: HashSet<(u32, i64)> = HashSet::new();
        let mut kept = 0usize;
        for rep in &reps {
            if kept >= top_k || rep.best_max_ov >= 0.12 {
                break;
            }
            let key = (rep.mode, (rep.best_ov * 1e3).round() as i64);
            if !seen_keys.insert(key) {
                continue;
            }
            let sqs: Vec<Square> = (0..n)
                .map(|i| Square {
                    x: rep.best_x[3 * i],
                    y: rep.best_x[3 * i + 1],
                    angle: normalize_angle(rep.best_x[3 * i + 2]),
                })
                .collect();
            let cand_p = Packing { n, squares: sqs };
            let src = format!(
                "smooth_gls_m{}_sh{:.4}_ov{:.4}_mx{:.4}_st{}_p{}",
                rep.mode, rep.shrink, rep.best_ov, rep.best_max_ov, rep.strikes, rep.passes
            );
            let rec = cand_p.to_candidate_record(&src);
            append_candidate_jsonl(out_jsonl, &rec)?;
            kept += 1;
            total_emitted += 1;
        }
        println!(
            "  smooth-gls n={:4} s0={:.5} fx/fy={:.2}/{:.2} edges={:4} th={:+.1}deg | ov0={:.4} -> ov={:.4} (mx={:.4}, p={}, st={}) kept={}/{}",
            n,
            s0,
            fg.fx,
            fg.fy,
            fg.edges.len(),
            theta_dom.to_degrees(),
            ov0_best,
            best_ov,
            best_mx,
            best_p,
            best_st,
            kept,
            reps.len()
        );
    }
    println!(
        "smooth-gls DONE in {:.2}s | puzzles={} replicas={} emitted={} out={}",
        t_all.elapsed().as_secs_f64(),
        loaded.len(),
        replicas,
        total_emitted,
        out_jsonl.display()
    );
    let _ = FRAC_PI_4;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::sat_overlap_exact;

    #[test]
    fn test_rounded_pen_exact_and_monotone() {
        let pairs = [
            ((0.0, 0.0, 0.0), (0.8, 0.0, 0.0)),
            ((0.0, 0.0, 0.2), (0.75, 0.25, -0.15)),
            ((0.0, 0.0, 0.4), (0.95, 0.65, 0.4)),
            ((0.0, 0.0, 0.0), (1.05, 0.0, 0.0)),
        ];
        for (a, b) in pairs {
            let sq_a = Square { x: a.0, y: a.1, angle: a.2 };
            let sq_b = Square { x: b.0, y: b.1, angle: b.2 };
            let exact = sat_overlap_exact(sq_a, sq_b, 1.0).max(0.0);
            let (p0, u0x, u0y) = rounded_pen_axis(a.0, a.1, a.2, b.0, b.1, b.2, 0.0);
            assert!(
                (p0 - exact).abs() < 1e-11,
                "r=0 mismatch: got {} exact {}",
                p0,
                exact
            );
            // Symmetry check for both r=0 and r=0.05
            for r in [0.0, 0.05] {
                let (p_ab, ux, uy) = rounded_pen_axis(a.0, a.1, a.2, b.0, b.1, b.2, r);
                let (p_ba, vx, vy) = rounded_pen_axis(b.0, b.1, b.2, a.0, a.1, a.2, r);
                assert!((p_ab - p_ba).abs() < 1e-11);
                if p_ab > 1e-12 {
                    assert!((ux + vx).abs() < 1e-10 && (uy + vy).abs() < 1e-10);
                }
            }
            // Monotonicity: larger rounding radius never increases overlap
            let (pr1, _, _) = rounded_pen_axis(a.0, a.1, a.2, b.0, b.1, b.2, 0.03);
            let (pr2, _, _) = rounded_pen_axis(a.0, a.1, a.2, b.0, b.1, b.2, 0.08);
            assert!(pr1 <= p0 + 1e-12 && pr2 <= pr1 + 1e-12);
            let _ = (u0x, u0y);
        }
    }

    #[test]
    fn test_extract_force_graph_grid_4() {
        let p = Packing {
            n: 4,
            squares: vec![
                Square { x: 0.5, y: 0.5, angle: 0.0 },
                Square { x: 1.5, y: 0.5, angle: 0.0 },
                Square { x: 0.5, y: 1.5, angle: 0.0 },
                Square { x: 1.5, y: 1.5, angle: 0.0 },
            ],
        };
        let fg = extract_force_graph(&p, 0.0).expect("extract_force_graph should succeed on 2x2");
        assert_eq!(fg.forces.len(), 4);
        assert!(fg.forces.iter().copied().fold(0.0f64, f64::max) > 0.0);
        assert!(!fg.edges.is_empty());
        assert!((fg.fx + fg.fy - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_rigid_cluster_move_reduces_overlap() {
        // 2x2 rigid block shifted slightly into left wall + 1 static obstacle square on bottom-right
        let s = 4.0;
        let x = vec![
            0.40, 1.00, 0.0,
            1.40, 1.00, 0.0,
            0.40, 2.00, 0.0,
            1.40, 2.00, 0.0,
            3.20, 3.20, 0.0,
        ];
        let mut g = SmoothGls::new(5, s, x);
        let e_before = g.total_energy(0.0);
        assert!(e_before > 0.005);
        let cluster = vec![0, 1, 2, 3];
        let in_cl = vec![true, true, true, true, false];
        let moved = g.apply_rigid_trials(&cluster, &in_cl, 0.0, true);
        let e_after = g.total_energy(0.0);
        assert!(moved, "expected rigid cluster move to accept");
        assert!(e_after < e_before, "expected {} < {}", e_after, e_before);
    }
}
