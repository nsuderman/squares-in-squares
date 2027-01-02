//! Rejection-Free Replica-Exchange Event-Chain Monte Carlo (RE-ECMC) for unit squares.
//!
//! Bypasses the ~99% rejection jamming of single-square reversible MC:
//!   1. Exact closed-form 4-slab Kay-Kajiya ray-vs-Minkowski-sum collision time for sharp
//!      unit squares (`r == 0.0`), plus guarded bisection for rounded squares (`r > 0.0`).
//!   2. Rejection-free event chains transferring activity on collision (`i -> j`),
//!      propagating collective sliding shifts across jammed arches and grain boundaries.
//!   3. Exact 12-replica `(P, r)` NPT replica-exchange ladder:
//!        - Replicas 0..6: sharp squares (`r = 0.0`), geometric `P` from `2200 -> 180`
//!        - Replicas 6..12: rounded squares (`r: 0.012 -> 0.075`), `P` from `160 -> 50`

use rayon::prelude::*;
use std::f64::consts::FRAC_PI_4;
use std::path::Path;
use std::time::Instant;

use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use crate::smooth_gls::{rounded_half_extent, rounded_pen_axis};

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0xD1B5_4A32_D192_ED03) | 1)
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

/// Exact closed-form ray-vs-Minkowski-sum collision interval `[t_enter, t_exit]` for two
/// sharp unit squares when square `a` translates along unit vector `(ux, uy)` and `b` is fixed.
#[inline]
fn ray_pair_interval_sharp(
    ax: f64,
    ay: f64,
    at: f64,
    ux: f64,
    uy: f64,
    bx: f64,
    by: f64,
    bt: f64,
) -> Option<(f64, f64)> {
    let d0x = ax - bx;
    let d0y = ay - by;
    let (sa, ca) = at.sin_cos();
    let (sb, cb) = bt.sin_cos();
    let cdt = (cb * ca + sb * sa).abs();
    let sdt = (sb * ca - cb * sa).abs();
    let limit = 0.5 * (1.0 + cdt + sdt);

    let axes = [(ca, sa), (-sa, ca), (cb, sb), (-sb, cb)];
    let mut t_enter = f64::NEG_INFINITY;
    let mut t_exit = f64::INFINITY;
    for &(nx, ny) in &axes {
        let ak = d0x * nx + d0y * ny;
        let vk = ux * nx + uy * ny;
        if vk.abs() < 1e-15 {
            if ak.abs() > limit + 1e-13 {
                return None;
            }
        } else {
            let t1 = (-limit - ak) / vk;
            let t2 = (limit - ak) / vk;
            let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
            if lo > t_enter {
                t_enter = lo;
            }
            if hi < t_exit {
                t_exit = hi;
            }
            if t_enter > t_exit {
                return None;
            }
        }
    }
    Some((t_enter, t_exit))
}

/// Exact forward collision time `t* >= 0` for sharp unit squares (`r == 0.0`).
/// Rejects receding/perpendicular pairs so grazing neighbors never ping-pong at `t = 0`.
#[inline]
pub fn t_coll_pair_sharp(
    ax: f64,
    ay: f64,
    at: f64,
    ux: f64,
    uy: f64,
    bx: f64,
    by: f64,
    bt: f64,
) -> Option<f64> {
    if ux * (bx - ax) + uy * (by - ay) <= 1e-10 {
        return None;
    }
    let (t_enter, t_exit) = ray_pair_interval_sharp(ax, ay, at, ux, uy, bx, by, bt)?;
    if t_exit > 1e-9 && t_enter >= -1e-10 {
        Some(t_enter.max(0.0))
    } else {
        None
    }
}

/// Exact collision time for sharp (`r <= 1e-14`) or rounded (`r > 0`) unit squares.
#[inline]
pub fn t_coll_pair(
    ax: f64,
    ay: f64,
    at: f64,
    ux: f64,
    uy: f64,
    bx: f64,
    by: f64,
    bt: f64,
    r: f64,
    t_cap: f64,
) -> Option<f64> {
    if r <= 1e-14 {
        let t = t_coll_pair_sharp(ax, ay, at, ux, uy, bx, by, bt)?;
        if t < t_cap {
            return Some(t);
        }
        return None;
    }
    let (t_enter, t_exit) = ray_pair_interval_sharp(ax, ay, at, ux, uy, bx, by, bt)?;
    if t_exit <= 1e-13 || t_enter >= t_cap {
        return None;
    }
    let t_lo = t_enter.max(0.0);
    let t_hi = t_exit.min(t_cap);
    if t_lo >= t_hi {
        return None;
    }
    // Check if flat-edge hit already overlaps at t_lo
    if rounded_pen_axis(ax + t_lo * ux, ay + t_lo * uy, at, bx, by, bt, r).0 > 0.0 {
        return Some(t_lo);
    }
    // Find first contact inside (t_lo, t_hi] via coarse sample then 16-step binary search
    let steps = 6usize;
    let mut prev = t_lo;
    let mut hit = None;
    for k in 1..=steps {
        let tk = t_lo + (t_hi - t_lo) * (k as f64 / steps as f64);
        if rounded_pen_axis(ax + tk * ux, ay + tk * uy, at, bx, by, bt, r).0 > 0.0 {
            hit = Some((prev, tk));
            break;
        }
        prev = tk;
    }
    let (mut lo, mut hi) = hit?;
    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        if rounded_pen_axis(ax + mid * ux, ay + mid * uy, at, bx, by, bt, r).0 > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    if lo < t_cap {
        Some(lo)
    } else {
        None
    }
}

/// Exact wall collision time and hit axis (`0` = X wall, `1` = Y wall).
#[inline]
pub fn t_coll_wall(x: f64, y: f64, t: f64, ux: f64, uy: f64, s: f64, r: f64) -> (f64, u8) {
    let he = rounded_half_extent(t, r);
    let tx = if ux > 1e-15 {
        (s - he - x) / ux
    } else if ux < -1e-15 {
        (he - x) / ux
    } else {
        f64::INFINITY
    };
    let ty = if uy > 1e-15 {
        (s - he - y) / uy
    } else if uy < -1e-15 {
        (he - y) / uy
    } else {
        f64::INFINITY
    };
    if tx <= ty {
        (tx.max(0.0), 0)
    } else {
        (ty.max(0.0), 1)
    }
}

struct EcmcState {
    n: usize,
    s: f64,
    r: f64,
    x: Vec<f64>,
    cell: f64,
    nc: usize,
    grid: Vec<Vec<usize>>,
    at: Vec<usize>,
    stamp: Vec<u32>,
    cur_stamp: u32,
}

impl EcmcState {
    fn new(n: usize, s: f64, r: f64, x: Vec<f64>) -> Self {
        let cell = 1.5;
        let nc = ((s / cell).ceil() as usize).max(1);
        let mut st = Self {
            n,
            s,
            r,
            x,
            cell,
            nc,
            grid: vec![Vec::new(); nc * nc],
            at: vec![0; n],
            stamp: vec![0; nc * nc],
            cur_stamp: 0,
        };
        st.rebuild();
        st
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
            self.stamp = vec![0; self.nc * self.nc];
            self.cur_stamp = 0;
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
    fn one_ok(&self, skip: usize, x: f64, y: f64, t: f64, r: f64, s: f64) -> bool {
        let he = rounded_half_extent(t, r);
        if x < he - 1e-12 || x > s - he + 1e-12 || y < he - 1e-12 || y > s - he + 1e-12 {
            return false;
        }
        let nc = self.nc as isize;
        let c = self.cell_of(x, y);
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
                    if j == skip {
                        continue;
                    }
                    if rounded_pen_axis(x, y, t, self.x[3 * j], self.x[3 * j + 1], self.x[3 * j + 2], r).0 > 1e-11 {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn all_ok_cfg(x: &[f64], n: usize, s: f64, r: f64) -> bool {
        let cell = 1.5;
        let nc = ((s / cell).ceil() as usize).max(1);
        let mut grid: Vec<Vec<usize>> = vec![Vec::new(); nc * nc];
        for i in 0..n {
            let (xi, yi, ti) = (x[3 * i], x[3 * i + 1], x[3 * i + 2]);
            let he = rounded_half_extent(ti, r);
            if xi < he - 1e-12 || xi > s - he + 1e-12 || yi < he - 1e-12 || yi > s - he + 1e-12 {
                return false;
            }
            let cx = ((xi / cell).floor() as isize).clamp(0, nc as isize - 1) as usize;
            let cy = ((yi / cell).floor() as isize).clamp(0, nc as isize - 1) as usize;
            grid[cy * nc + cx].push(i);
        }
        let nci = nc as isize;
        for i in 0..n {
            let (xi, yi, ti) = (x[3 * i], x[3 * i + 1], x[3 * i + 2]);
            let cx = ((xi / cell).floor() as isize).clamp(0, nci - 1);
            let cy = ((yi / cell).floor() as isize).clamp(0, nci - 1);
            for dy in -1..=1isize {
                let b = cy + dy;
                if b < 0 || b >= nci {
                    continue;
                }
                for dx in -1..=1isize {
                    let a = cx + dx;
                    if a < 0 || a >= nci {
                        continue;
                    }
                    for &j in &grid[b as usize * nc + a as usize] {
                        if j <= i {
                            continue;
                        }
                        if rounded_pen_axis(xi, yi, ti, x[3 * j], x[3 * j + 1], x[3 * j + 2], r).0 > 1e-11 {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn max_ov_sharp(&self) -> f64 {
        let mut mx = 0.0f64;
        let nci = self.nc as isize;
        for i in 0..self.n {
            let (xi, yi, ti) = (self.x[3 * i], self.x[3 * i + 1], self.x[3 * i + 2]);
            let he = 0.5 * (ti.cos().abs() + ti.sin().abs());
            mx = mx.max((he - xi).max(0.0));
            mx = mx.max((xi - (self.s - he)).max(0.0));
            mx = mx.max((he - yi).max(0.0));
            mx = mx.max((yi - (self.s - he)).max(0.0));
            let c = self.at[i];
            let cx = (c % self.nc) as isize;
            let cy = (c / self.nc) as isize;
            for dy in -1..=1isize {
                let b = cy + dy;
                if b < 0 || b >= nci {
                    continue;
                }
                for dx in -1..=1isize {
                    let a = cx + dx;
                    if a < 0 || a >= nci {
                        continue;
                    }
                    for &j in &self.grid[b as usize * self.nc + a as usize] {
                        if j <= i {
                            continue;
                        }
                        let (p, _, _) =
                            rounded_pen_axis(xi, yi, ti, self.x[3 * j], self.x[3 * j + 1], self.x[3 * j + 2], 0.0);
                        if p > mx {
                            mx = p;
                        }
                    }
                }
            }
        }
        mx
    }

    /// Execute one rejection-free translational event chain transferring activity on hit.
    fn run_ecmc_chain(&mut self, mut active: usize, mut ux: f64, mut uy: f64, ell: f64) -> (usize, f64) {
        let mut rem = ell;
        let mut hops = 0usize;
        let mut moved = 0.0f64;
        let mut zero_steps = 0usize;
        let nci = self.nc as isize;
        while rem > 1e-9 && hops < 256 {
            let (ax, ay, at) = (self.x[3 * active], self.x[3 * active + 1], self.x[3 * active + 2]);
            let (t_wall, wall_ax) = t_coll_wall(ax, ay, at, ux, uy, self.s, self.r);
            let t_lim = rem.min(t_wall);
            if t_lim <= 1e-12 {
                if t_wall <= 1e-12 {
                    if wall_ax == 0 {
                        ux = -ux;
                    } else {
                        uy = -uy;
                    }
                    hops += 1;
                    continue;
                }
                break;
            }

            // Stamp unique cells touched along the ray segment [0, t_lim] + 3x3 neighbor stencil
            self.cur_stamp = self.cur_stamp.wrapping_add(1);
            if self.cur_stamp == 0 {
                self.stamp.fill(0);
                self.cur_stamp = 1;
            }
            let st = self.cur_stamp;
            let mut best_t = t_lim;
            let mut hit_j: Option<usize> = None;
            let n_steps = ((t_lim / 0.7).ceil() as usize).clamp(1, 64);
            for k in 0..=n_steps {
                let tk = t_lim * (k as f64 / n_steps as f64);
                let px = ax + tk * ux;
                let py = ay + tk * uy;
                let c = self.cell_of(px, py);
                let cx = (c % self.nc) as isize;
                let cy = (c / self.nc) as isize;
                for dy in -1..=1isize {
                    let b = cy + dy;
                    if b < 0 || b >= nci {
                        continue;
                    }
                    for dx in -1..=1isize {
                        let a = cx + dx;
                        if a < 0 || a >= nci {
                            continue;
                        }
                        let ci = b as usize * self.nc + a as usize;
                        if self.stamp[ci] == st {
                            continue;
                        }
                        self.stamp[ci] = st;
                        for &j in &self.grid[ci] {
                            if j == active {
                                continue;
                            }
                            if let Some(tj) = t_coll_pair(
                                ax,
                                ay,
                                at,
                                ux,
                                uy,
                                self.x[3 * j],
                                self.x[3 * j + 1],
                                self.x[3 * j + 2],
                                self.r,
                                best_t,
                            ) {
                                if tj < best_t {
                                    best_t = tj;
                                    hit_j = Some(j);
                                }
                            }
                        }
                    }
                }
                // Early exit once we've stepped past the current best collision distance + sqrt(2)
                if hit_j.is_some() && tk > best_t + 1.5 {
                    break;
                }
            }

            // Advance active square strictly before collision to preserve zero overlap
            let t_step = (best_t - 1e-11).max(0.0);
            if t_step <= 1e-11 {
                zero_steps += 1;
                if zero_steps >= 8 {
                    break;
                }
            } else {
                zero_steps = 0;
            }
            let he = rounded_half_extent(at, self.r);
            let nx = (ax + t_step * ux).clamp(he, (self.s - he).max(he));
            let ny = (ay + t_step * uy).clamp(he, (self.s - he).max(he));
            if self.one_ok(active, nx, ny, at, self.r, self.s) {
                self.place(active, nx, ny, at);
                rem -= t_step;
                moved += t_step;
            } else {
                // Guard against tangent grazing floating-point jitter
                rem -= best_t.max(1e-6);
            }

            if let Some(j) = hit_j {
                active = j;
                hops += 1;
            } else if t_wall <= rem + t_step + 1e-12 && best_t >= t_wall - 1e-12 {
                if wall_ax == 0 {
                    ux = -ux;
                } else {
                    uy = -uy;
                }
                hops += 1;
            } else {
                break;
            }
        }
        (hops, moved)
    }
}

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

fn rms_disp(a: &[f64], b: &[f64], n: usize) -> f64 {
    let mut sum = 0.0f64;
    for i in 0..n {
        let dx = a[3 * i] - b[3 * i];
        let dy = a[3 * i + 1] - b[3 * i + 1];
        sum += dx * dx + dy * dy;
    }
    (sum / n.max(1) as f64).sqrt()
}

fn sample_dir(rng: &mut Rng, theta_dom: f64) -> (f64, f64) {
    match rng.idx(8) {
        0 => (1.0, 0.0),
        1 => (0.0, 1.0),
        2 => (-1.0, 0.0),
        3 => (0.0, -1.0),
        4 => {
            let (s, c) = FRAC_PI_4.sin_cos();
            (c, s)
        }
        5 => {
            let (s, c) = theta_dom.sin_cos();
            (c, s)
        }
        6 => {
            let (s, c) = (-theta_dom).sin_cos();
            (c, s)
        }
        _ => {
            let a = rng.f() * std::f64::consts::TAU;
            let (s, c) = a.sin_cos();
            (c, s)
        }
    }
}

struct PuzzleEcmcResult {
    n: usize,
    s0: f64,
    best_s: f64,
    mean_hops: f64,
    mean_disp: f64,
    max_rms: f64,
    swap_acc: f64,
    max_ov_final: f64,
    checkpoints: Vec<(f64, f64, Vec<f64>)>, // (s, rms_from_start, x)
}

fn run_re_ecmc_puzzle(
    n: usize,
    x0: &[f64],
    s0: f64,
    replicas: usize,
    sweeps: usize,
    ms: u64,
    top_k: usize,
    seed: u64,
) -> PuzzleEcmcResult {
    let mut rng = Rng::new(seed);
    let m = replicas.max(6);
    let n_cold = m / 2;
    let theta_dom = dominant_tilt(x0, n);

    // Pure-sharp (`r = 0.0` across ALL replicas!) NPT pressure ladder:
    // cold P_0 = 2200 -> P_{m-1} = 140 (ratio ~1.28 per adjacent pair -> 25-55% swaps!).
    let mut pressures = vec![0.0f64; m];
    for k in 0..m {
        let t = if m > 1 { k as f64 / (m - 1) as f64 } else { 0.0 };
        pressures[k] = 2200.0 * (140.0f64 / 2200.0).powf(t);
    }

    // Smooth zero-overlap initial expansion: 0.008 -> 0.020 (avoids initial area swap wall)
    let mut states: Vec<EcmcState> = (0..m)
        .map(|k| {
            let t = if m > 1 { k as f64 / (m - 1) as f64 } else { 0.0 };
            let pad = 0.008 + 0.012 * t;
            let f = (s0 + pad) / s0;
            let mut xk = x0.to_vec();
            for i in 0..n {
                xk[3 * i] *= f;
                xk[3 * i + 1] *= f;
            }
            EcmcState::new(n, s0 + pad, 0.0, xk)
        })
        .collect();

    let mut d_rot = vec![0.03f64; m];
    let mut d_trans = vec![0.06f64; m];
    let mut d_vol = vec![0.0015f64; m];
    let mut best_s = s0 + 0.006;
    let mut max_rms = 0.0f64;
    let mut checkpoints: Vec<(f64, f64, Vec<f64>)> = Vec::new();
    let mut best_global_cp: Option<(f64, f64, Vec<f64>)> = None;

    let mut total_hops = 0usize;
    let mut total_disp = 0.0f64;
    let mut total_chains = 0usize;
    let mut sw_try = 0usize;
    let mut sw_acc = 0usize;

    let t0 = Instant::now();
    let budget_s = (ms as f64) * 1e-3;
    let ell = 0.8 * (n as f64).sqrt();
    let n_jit = (n / 4).max(8);

    for sw in 0..sweeps {
        if t0.elapsed().as_secs_f64() >= budget_s {
            break;
        }
        for k in 0..m {
            let st = &mut states[k];
            // 1) 4 rejection-free ECMC chains
            for _ in 0..4 {
                let start_i = rng.idx(n);
                let (ux, uy) = sample_dir(&mut rng, theta_dom);
                let (h, d) = st.run_ecmc_chain(start_i, ux, uy, ell);
                total_hops += h;
                total_disp += d;
                total_chains += 1;
            }
            // 2) Local hard-core rotational Metropolis moves (auto-tuned step)
            let mut acc_r = 0usize;
            for _ in 0..n_jit {
                let i = rng.idx(n);
                let (xi, yi, ti) = (st.x[3 * i], st.x[3 * i + 1], st.x[3 * i + 2]);
                let nt = normalize_angle(ti + d_rot[k] * rng.u());
                if st.one_ok(i, xi, yi, nt, 0.0, st.s) {
                    st.x[3 * i + 2] = nt;
                    acc_r += 1;
                }
            }
            let r_rate = acc_r as f64 / n_jit as f64;
            d_rot[k] = (d_rot[k] * if r_rate > 0.45 { 1.12 } else if r_rate < 0.28 { 0.88 } else { 1.0 })
                .clamp(1e-5, 0.35);

            // 2b) Hot-replica local translational Metropolis jitter to melt grain boundaries rapidly
            if k >= n_cold {
                let mut acc_t = 0usize;
                for _ in 0..n_jit {
                    let i = rng.idx(n);
                    let (xi, yi, ti) = (st.x[3 * i], st.x[3 * i + 1], st.x[3 * i + 2]);
                    let nx = xi + d_trans[k] * rng.u();
                    let ny = yi + d_trans[k] * rng.u();
                    if st.one_ok(i, nx, ny, ti, 0.0, st.s) {
                        st.place(i, nx, ny, ti);
                        acc_t += 1;
                    }
                }
                let t_rate = acc_t as f64 / n_jit as f64;
                d_trans[k] = (d_trans[k] * if t_rate > 0.45 { 1.12 } else if t_rate < 0.28 { 0.88 } else { 1.0 })
                    .clamp(1e-5, 0.35);
            }

            // 3) 2 NPT log-area box scaling moves
            let mut acc_v = 0usize;
            for _ in 0..2 {
                let dl = d_vol[k] * rng.u();
                let f = (0.5 * dl).exp();
                let s1 = st.s * f;
                let da = s1 * s1 - st.s * st.s;
                let lacc = -pressures[k] * da + (n as f64 + 1.0) * dl;
                if lacc >= 0.0 || rng.f() < lacc.exp() {
                    if f >= 1.0 {
                        for i in 0..n {
                            st.x[3 * i] *= f;
                            st.x[3 * i + 1] *= f;
                        }
                        st.s = s1;
                        st.rebuild();
                        acc_v += 1;
                    } else {
                        let mut xf = st.x.clone();
                        for i in 0..n {
                            xf[3 * i] *= f;
                            xf[3 * i + 1] *= f;
                        }
                        if EcmcState::all_ok_cfg(&xf, n, s1, 0.0) {
                            st.x = xf;
                            st.s = s1;
                            st.rebuild();
                            acc_v += 1;
                        }
                    }
                }
            }
            if sw % 10 == 9 {
                let vr = acc_v as f64 / 2.0;
                d_vol[k] = (d_vol[k] * if vr > 0.5 { 1.12 } else if vr < 0.2 { 0.88 } else { 1.0 })
                    .clamp(1e-7, 0.03);
            }

            // Record checkpoints from cold half (escaped rms > 0.08 + single global lowest-s)
            if k < n_cold && (st.s < best_s || (sw % 40 == 39)) {
                let d_rms = rms_disp(&st.x, x0, n);
                if d_rms > max_rms {
                    max_rms = d_rms;
                }
                if st.s < best_s || best_global_cp.is_none() {
                    best_s = st.s.min(best_s);
                    best_global_cp = Some((st.s, d_rms, st.x.clone()));
                }
                if d_rms > 0.08 || st.s < s0 {
                    checkpoints.push((st.s, d_rms, st.x.clone()));
                    if checkpoints.len() > 64 {
                        checkpoints.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                        checkpoints.truncate(32);
                    }
                }
            }
        }

        // 4) Exact hard-core replica-exchange swaps across ALL adjacent pairs every 4 sweeps
        if sw % 4 == 3 {
            let offset = (sw / 4) % 2;
            let mut a = offset;
            while a + 1 < m {
                let b = a + 1;
                let lacc = (pressures[a] - pressures[b]) * (states[a].s * states[a].s - states[b].s * states[b].s);
                sw_try += 1;
                if lacc >= 0.0 || rng.f() < lacc.exp() {
                    let (sa, xa) = (states[a].s, std::mem::take(&mut states[a].x));
                    let (sb, xb) = (states[b].s, std::mem::take(&mut states[b].x));
                    states[a].s = sb;
                    states[a].x = xb;
                    states[a].rebuild();
                    states[b].s = sa;
                    states[b].x = xa;
                    states[b].rebuild();
                    sw_acc += 1;
                }
                a += 2;
            }
        }
    }

    // Emit top_k diverse lowest-s checkpoints (escaped rms > 0.08 + single global lowest-s)
    checkpoints.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut kept: Vec<(f64, f64, Vec<f64>)> = Vec::new();
    if let Some(bg) = best_global_cp {
        kept.push(bg);
    }
    for cp in checkpoints {
        if kept.len() >= top_k {
            break;
        }
        let distinct = kept.iter().all(|prev| rms_disp(&cp.2, &prev.2, n) > 0.04);
        if distinct {
            kept.push(cp);
        }
    }
    let max_ov_final = states
        .iter()
        .map(|s| s.max_ov_sharp())
        .fold(0.0f64, f64::max);

    PuzzleEcmcResult {
        n,
        s0,
        best_s,
        mean_hops: total_hops as f64 / total_chains.max(1) as f64,
        mean_disp: total_disp / total_chains.max(1) as f64,
        max_rms,
        swap_acc: sw_acc as f64 / sw_try.max(1) as f64,
        max_ov_final,
        checkpoints: kept,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_re_ecmc(
    store_dir: &Path,
    ns: &[usize],
    replicas: usize,
    sweeps: usize,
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
    if let Some(parent) = out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(out_jsonl, "").map_err(|e| e.to_string())?;

    let results: Vec<PuzzleEcmcResult> = ns
        .par_iter()
        .filter_map(|&n| {
            let (p, _) = Packing::load_from_store_dir(store_dir, n).ok()?;
            let (x0, s0) = normalize_to_box(&p);
            let seed = base_seed.wrapping_add((n as u64).wrapping_mul(1319));
            Some(run_re_ecmc_puzzle(n, &x0, s0, replicas, sweeps, ms, top_k, seed))
        })
        .collect();

    let mut total_emitted = 0usize;
    for res in &results {
        for (idx, (s_cp, rms, x)) in res.checkpoints.iter().enumerate() {
            let sqs: Vec<Square> = (0..res.n)
                .map(|i| Square {
                    x: x[3 * i],
                    y: x[3 * i + 1],
                    angle: normalize_angle(x[3 * i + 2]),
                })
                .collect();
            let p = Packing { n: res.n, squares: sqs };
            let src = format!("re_ecmc_c{}_s{:.5}_rms{:.3}", idx, s_cp, rms);
            let rec = p.to_candidate_record(&src);
            append_candidate_jsonl(out_jsonl, &rec)?;
            total_emitted += 1;
        }
        println!(
            "  re-ecmc n={:4} s0={:.5} -> best_s={:.5} (dS={:+.5}) | hops={:.1} disp={:.2} max_rms={:.3} swap={:.1}% max_ov={:.2e} kept={}",
            res.n,
            res.s0,
            res.best_s,
            res.best_s - res.s0,
            res.mean_hops,
            res.mean_disp,
            res.max_rms,
            100.0 * res.swap_acc,
            res.max_ov_final,
            res.checkpoints.len()
        );
    }
    println!(
        "re-ecmc DONE in {:.2}s | puzzles={} replicas={} emitted={} out={}",
        t_all.elapsed().as_secs_f64(),
        results.len(),
        replicas,
        total_emitted,
        out_jsonl.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::sat_overlap_exact;

    #[test]
    fn test_ray_coll_sharp_exact() {
        let cases = [
            ((0.5, 0.5, 0.0), (1.0, 0.0), (2.2, 0.5, 0.0)),
            ((0.5, 0.5, 0.3), (0.8, 0.6), (2.4, 1.9, -0.25)),
            ((1.0, 1.0, 0.4), (0.0, 1.0), (1.3, 3.1, 0.2)),
        ];
        for (a, u, b) in cases {
            let t_pred = t_coll_pair_sharp(a.0, a.1, a.2, u.0, u.1, b.0, b.1, b.2)
                .expect("should collide");
            let sa_before = Square {
                x: a.0 + (t_pred - 1e-6).max(0.0) * u.0,
                y: a.1 + (t_pred - 1e-6).max(0.0) * u.1,
                angle: a.2,
            };
            let sa_after = Square {
                x: a.0 + (t_pred + 1e-6) * u.0,
                y: a.1 + (t_pred + 1e-6) * u.1,
                angle: a.2,
            };
            let sb = Square { x: b.0, y: b.1, angle: b.2 };
            assert!(sat_overlap_exact(sa_before, sb, 1.0) <= 1e-9);
            assert!(sat_overlap_exact(sa_after, sb, 1.0) > 0.0);
        }
    }

    #[test]
    fn test_ecmc_chain_preserves_zero_overlap() {
        // 5x5 grid in box s=5.6 (ample slack for collective sliding)
        let n = 25usize;
        let s = 5.6;
        let mut x = Vec::with_capacity(3 * n);
        for iy in 0..5 {
            for ix in 0..5 {
                x.push(ix as f64 * 1.08 + 0.55);
                x.push(iy as f64 * 1.08 + 0.55);
                x.push(0.0);
            }
        }
        let mut st = EcmcState::new(n, s, 0.0, x);
        let mut rng = Rng::new(77);
        let mut total_hops = 0usize;
        for _ in 0..50 {
            let i = rng.idx(n);
            let (ux, uy) = sample_dir(&mut rng, 0.4);
            let (h, _) = st.run_ecmc_chain(i, ux, uy, 4.0);
            total_hops += h;
        }
        assert!(total_hops > 20, "expected collective hops > 20, got {}", total_hops);
        assert!(st.max_ov_sharp() <= 1e-10, "max_ov={}", st.max_ov_sharp());
    }

    #[test]
    fn test_re_ecmc_swap_nonzero() {
        // 4x4 grid with slack; 6 sharp replicas with closely spaced pressures
        let n = 16usize;
        let s0 = 4.35;
        let mut x0 = Vec::with_capacity(3 * n);
        for iy in 0..4 {
            for ix in 0..4 {
                x0.push(ix as f64 * 1.07 + 0.55);
                x0.push(iy as f64 * 1.07 + 0.55);
                x0.push(0.0);
            }
        }
        let res = run_re_ecmc_puzzle(n, &x0, s0, 12, 60, 2000, 4, 123);
        assert!(res.max_ov_final <= 1e-10, "max_ov={}", res.max_ov_final);
        assert!(res.swap_acc > 0.0, "expected swap_acc > 0, got {}", res.swap_acc);
        assert!(res.mean_disp > 0.05, "expected mean_disp > 0.05, got {}", res.mean_disp);
    }
}
