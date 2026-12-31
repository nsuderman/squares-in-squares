use crate::band_seeds::bipartite_mis;
use crate::closure::load_all_store;
use crate::dd_sat::center_packing;
use crate::geom::{bounding_box, max_overlap, sat_overlap_exact, EnergyParams};
use crate::graft_milp::{milp_upright_refill, HighsMipCtx};
use crate::hopper::find_top_voids;
use crate::lbfgs::Lbfgs;
use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use crate::slp::{slp_compact_with_ctx, slp_polish, HighsCtx};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

/// Exact 1D sheared-lane geometry inside `[0, l_box]^2`.
/// Internal tilted-tilted spacing and perpendicular lane spacing `dv` are EXACT `1.0`.
/// ONLY the upright-tilted interface uses `iface_tol`.
#[derive(Clone)]
pub struct LaneGrid {
    pub l_box: f64,
    pub deg: f64,
    pub rad: f64,
    pub ca: f64,
    pub sa: f64,
    pub v0: f64,
    pub iface_tol: f64,
    pub transpose: bool,
    pub he_box: f64,
    pub lim_ut: f64,
    pub r0: i32,
    pub r1: i32,
    /// Per-lane `(v, u_lo, u_hi)`. Empty lane has `u_hi < u_lo`.
    pub u_box: Vec<(f64, f64, f64)>,
}

impl LaneGrid {
    /// `clip_plane`: optional `(a, b, c)` in grid coordinates enforcing `a * x + b * y <= c`.
    pub fn new(
        l_box: f64,
        deg: f64,
        v0: f64,
        iface_tol: f64,
        transpose: bool,
        clip_plane: Option<(f64, f64, f64)>,
    ) -> Self {
        let rad = deg.to_radians();
        let (sa, ca) = rad.sin_cos();
        let he_box = 0.5 * (ca.abs() + sa.abs());
        let lim_ut = 0.5 * (1.0 - iface_tol).max(0.5) * (1.0 + ca.abs() + sa.abs());

        let corners = [(0.0, 0.0), (l_box, 0.0), (0.0, l_box), (l_box, l_box)];
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for (x, y) in corners {
            let v = -x * sa + y * ca;
            if v < vmin {
                vmin = v;
            }
            if v > vmax {
                vmax = v;
            }
        }
        let r0 = (vmin - v0).floor() as i32;
        let r1 = (vmax - v0).ceil() as i32;
        let n_lanes = (r1 - r0 + 1).max(0) as usize;
        let mut u_box = Vec::with_capacity(n_lanes);

        for r in r0..=r1 {
            let v = v0 + r as f64;
            let mut u_lo = (he_box + v * sa) / ca;
            let mut u_hi = (l_box - he_box + v * sa) / ca;
            if sa.abs() > 1e-12 {
                let mut a1 = (he_box - v * ca) / sa;
                let mut a2 = (l_box - he_box - v * ca) / sa;
                if a1 > a2 {
                    std::mem::swap(&mut a1, &mut a2);
                }
                if a1 > u_lo {
                    u_lo = a1;
                }
                if a2 < u_hi {
                    u_hi = a2;
                }
            } else if !(he_box <= v * ca && v * ca <= l_box - he_box) {
                u_lo = 1.0;
                u_hi = -1.0;
            }

            if let Some((a, b, c)) = clip_plane {
                // a*(u*ca - v*sa) + b*(u*sa + v*ca) <= c
                // coeff_u * u <= c - coeff_v * v
                let coeff_u = a * ca + b * sa;
                let coeff_v = -a * sa + b * ca;
                let rhs = c - coeff_v * v;
                if coeff_u.abs() > 1e-12 {
                    let bound = rhs / coeff_u;
                    if coeff_u > 0.0 {
                        if bound < u_hi {
                            u_hi = bound;
                        }
                    } else if bound > u_lo {
                        u_lo = bound;
                    }
                } else if rhs < 0.0 {
                    u_lo = 1.0;
                    u_hi = -1.0;
                }
            }

            u_box.push((v, u_lo, u_hi));
        }

        Self {
            l_box,
            deg,
            rad,
            ca,
            sa,
            v0,
            iface_tol,
            transpose,
            he_box,
            lim_ut,
            r0,
            r1,
            u_box,
        }
    }

    #[inline]
    pub fn num_lanes(&self) -> usize {
        self.u_box.len()
    }

    /// Exact 4-SAT forbidden `(lane_idx, lo, hi)` intervals for one upright square at `(ux, uy)` (in grid coords).
    pub fn cell_forbs(&self, ux: f64, uy: f64) -> Vec<(usize, f64, f64)> {
        let uu = ux * self.ca + uy * self.sa;
        let uv = -ux * self.sa + uy * self.ca;
        let n_lanes = self.u_box.len();
        if n_lanes == 0 {
            return Vec::new();
        }
        let lmin = ((uv - self.lim_ut - self.v0).floor() as i32 - self.r0).max(0) as usize;
        let lmax =
            ((uv + self.lim_ut - self.v0).ceil() as i32 - self.r0).min(n_lanes as i32 - 1);
        if lmax < lmin as i32 {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(4);
        for li in lmin..=(lmax as usize) {
            let (v, u_lo, u_hi) = self.u_box[li];
            if u_hi < u_lo || (v - uv).abs() >= self.lim_ut {
                continue;
            }
            let mut lo = (uu - self.lim_ut).max((ux - self.lim_ut + v * self.sa) / self.ca);
            let mut hi = (uu + self.lim_ut).min((ux + self.lim_ut + v * self.sa) / self.ca);
            if lo >= hi {
                continue;
            }
            if self.sa.abs() > 1e-12 {
                let mut b1 = (uy - self.lim_ut - v * self.ca) / self.sa;
                let mut b2 = (uy + self.lim_ut - v * self.ca) / self.sa;
                if b1 > b2 {
                    std::mem::swap(&mut b1, &mut b2);
                }
                if b1 > lo {
                    lo = b1;
                }
                if b2 < hi {
                    hi = b2;
                }
            } else if (v * self.ca - uy).abs() >= self.lim_ut {
                continue;
            }
            if lo < hi && hi > u_lo && lo < u_hi {
                out.push((li, lo, hi));
            }
        }
        out
    }

    /// Zero-alloc evaluation of one lane: returns `(count, frac_slack_sum)`.
    #[inline]
    pub fn eval_lane(&self, li: usize, fs: &[(f64, f64)], scratch: &mut Vec<(f64, f64)>) -> (usize, f64) {
        let (_v, u_lo, u_hi) = self.u_box[li];
        if u_hi < u_lo {
            return (0, 0.0);
        }
        if fs.is_empty() {
            let span = u_hi - u_lo;
            let fl = (span + 1e-9).floor();
            return (fl as usize + 1, (span - fl).max(0.0));
        }
        scratch.clear();
        scratch.extend_from_slice(fs);
        if scratch.len() <= 16 {
            for i in 1..scratch.len() {
                let key = scratch[i];
                let mut j = i;
                while j > 0 && scratch[j - 1].0 > key.0 {
                    scratch[j] = scratch[j - 1];
                    j -= 1;
                }
                scratch[j] = key;
            }
        } else {
            scratch.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        }

        let mut cur = u_lo;
        let mut cnt = 0usize;
        let mut frac = 0.0f64;
        for &(fl, fh) in scratch.iter() {
            if fl > cur {
                let sh = fl.min(u_hi);
                if sh >= cur {
                    let span = sh - cur;
                    let fll = (span + 1e-9).floor();
                    cnt += fll as usize + 1;
                    frac += (span - fll).max(0.0);
                }
            }
            if fh > cur {
                cur = fh;
            }
            if cur > u_hi {
                break;
            }
        }
        if cur <= u_hi {
            let span = u_hi - cur;
            let fll = (span + 1e-9).floor();
            cnt += fll as usize + 1;
            frac += (span - fll).max(0.0);
        }
        (cnt, frac)
    }

    #[inline]
    fn to_world_square(&self, u: f64, v: f64) -> Square {
        let gx = u * self.ca - v * self.sa;
        let gy = u * self.sa + v * self.ca;
        if self.transpose {
            Square {
                x: gy,
                y: gx,
                angle: normalize_angle(-self.rad),
            }
        } else {
            Square {
                x: gx,
                y: gy,
                angle: normalize_angle(self.rad),
            }
        }
    }

    /// Extract tilted squares from per-lane forbidden intervals, centering each run
    /// inside its free segment `[a, b]` to halve boundary overlap on both ends.
    pub fn extract_squares(&self, lane_forbs: &[Vec<(f64, f64)>]) -> Vec<Square> {
        let mut out = Vec::with_capacity(256);
        let mut scratch: Vec<(f64, f64)> = Vec::with_capacity(32);
        for (li, fs) in lane_forbs.iter().enumerate() {
            let (v, u_lo, u_hi) = self.u_box[li];
            if u_hi < u_lo {
                continue;
            }
            scratch.clear();
            scratch.extend_from_slice(fs);
            scratch.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

            let mut cur = u_lo;
            for &(fl, fh) in &scratch {
                if fl > cur {
                    let sh = fl.min(u_hi);
                    if sh >= cur {
                        let span = sh - cur;
                        let c = (span + 1e-9).floor() as usize + 1;
                        let pad = 0.5 * (span - (c - 1) as f64).max(0.0);
                        for m in 0..c {
                            let u = cur + pad + m as f64;
                            out.push(self.to_world_square(u, v));
                        }
                    }
                }
                if fh > cur {
                    cur = fh;
                }
                if cur > u_hi {
                    break;
                }
            }
            if cur <= u_hi {
                let span = u_hi - cur;
                let c = (span + 1e-9).floor() as usize + 1;
                let pad = 0.5 * (span - (c - 1) as f64).max(0.0);
                for m in 0..c {
                    let u = cur + pad + m as f64;
                    out.push(self.to_world_square(u, v));
                }
            }
        }
        out
    }

    /// Build lane_forbs fresh from world-coordinate upright squares and extract tilted squares.
    pub fn extract_squares_avoiding(&self, uprights: &[Square]) -> Vec<Square> {
        let mut lane_forbs: Vec<Vec<(f64, f64)>> = vec![Vec::new(); self.num_lanes()];
        for u in uprights {
            let (ux, uy) = if self.transpose { (u.y, u.x) } else { (u.x, u.y) };
            for (li, lo, hi) in self.cell_forbs(ux, uy) {
                lane_forbs[li].push((lo, hi));
            }
        }
        self.extract_squares(&lane_forbs)
    }

    /// Fast count-only evaluation avoiding arbitrary world-coordinate upright squares.
    pub fn count_avoiding(&self, uprights: &[Square]) -> usize {
        let mut lane_forbs: Vec<Vec<(f64, f64)>> = vec![Vec::new(); self.num_lanes()];
        for u in uprights {
            let (ux, uy) = if self.transpose { (u.y, u.x) } else { (u.x, u.y) };
            for (li, lo, hi) in self.cell_forbs(ux, uy) {
                lane_forbs[li].push((lo, hi));
            }
        }
        let mut scratch = Vec::with_capacity(32);
        let mut tot = 0usize;
        for li in 0..self.num_lanes() {
            tot += self.eval_lane(li, &lane_forbs[li], &mut scratch).0;
        }
        tot
    }
}

#[inline]
fn remove_interval(vec: &mut Vec<(f64, f64)>, target: (f64, f64)) {
    if let Some(pos) = vec.iter().position(|&x| x.0 == target.0 && x.1 == target.1) {
        vec.swap_remove(pos);
    } else if let Some(pos) = vec
        .iter()
        .position(|&x| (x.0 - target.0).abs() < 1e-12 && (x.1 - target.1).abs() < 1e-12)
    {
        vec.swap_remove(pos);
    }
}

#[inline]
fn add_cell_to_lanes(
    grid: &LaneGrid,
    forbs: &[(usize, f64, f64)],
    lane_forbs: &mut [Vec<(f64, f64)>],
    lane_cnt: &mut [usize],
    lane_frac: &mut [f64],
    t_cnt: &mut usize,
    frac_sum: &mut f64,
    scratch: &mut Vec<(f64, f64)>,
) {
    for &(li, lo, hi) in forbs {
        *t_cnt -= lane_cnt[li];
        *frac_sum -= lane_frac[li];
        lane_forbs[li].push((lo, hi));
        let (nc, nf) = grid.eval_lane(li, &lane_forbs[li], scratch);
        lane_cnt[li] = nc;
        lane_frac[li] = nf;
        *t_cnt += nc;
        *frac_sum += nf;
    }
}

#[inline]
fn rem_cell_from_lanes(
    grid: &LaneGrid,
    forbs: &[(usize, f64, f64)],
    lane_forbs: &mut [Vec<(f64, f64)>],
    lane_cnt: &mut [usize],
    lane_frac: &mut [f64],
    t_cnt: &mut usize,
    frac_sum: &mut f64,
    scratch: &mut Vec<(f64, f64)>,
) {
    for &(li, lo, hi) in forbs {
        *t_cnt -= lane_cnt[li];
        *frac_sum -= lane_frac[li];
        remove_interval(&mut lane_forbs[li], (lo, hi));
        let (nc, nf) = grid.eval_lane(li, &lane_forbs[li], scratch);
        lane_cnt[li] = nc;
        lane_frac[li] = nf;
        *t_cnt += nc;
        *frac_sum += nf;
    }
}

#[derive(Clone)]
pub struct ForgeCandidate {
    pub squares: Vec<Square>,
    pub u_cnt: usize,
    pub t_cnt: usize,
    pub l_box: f64,
    pub tag: String,
}

#[inline]
fn make_upright_squares(
    k: usize,
    f: f64,
    c_l: &[usize],
    c_r: &[usize],
    s_l: usize,
    s_r: usize,
    transpose: bool,
) -> Vec<Square> {
    let mut out = Vec::with_capacity(k * k);
    for j in 0..k {
        let yl = j as f64 + 0.5 + if j >= s_l { f } else { 0.0 };
        for i in 0..c_l[j] {
            let xl = i as f64 + 0.5;
            if transpose {
                out.push(Square {
                    x: yl,
                    y: xl,
                    angle: 0.0,
                });
            } else {
                out.push(Square {
                    x: xl,
                    y: yl,
                    angle: 0.0,
                });
            }
        }
        let yr = j as f64 + 0.5 + if j >= s_r { f } else { 0.0 };
        for i in (k - c_r[j])..k {
            let xr = i as f64 + 0.5 + f;
            if transpose {
                out.push(Square {
                    x: yr,
                    y: xr,
                    angle: 0.0,
                });
            } else {
                out.push(Square {
                    x: xr,
                    y: yr,
                    angle: 0.0,
                });
            }
        }
    }
    out
}

/// Precompute y-conflict lists for left/right staircase rows given anchor splits `s_l, s_r`.
#[inline]
fn row_y_conflict(_k: usize, f: f64, s_l: usize, s_r: usize, j_l: usize, j_r: usize) -> bool {
    let yl = j_l as f64 + 0.5 + if j_l >= s_l { f } else { 0.0 };
    let yr = j_r as f64 + 0.5 + if j_r >= s_r { f } else { 0.0 };
    (yl - yr).abs() < 1.0 - 1e-9
}

#[inline]
fn check_left_ok(k: usize, f: f64, s_l: usize, s_r: usize, j: usize, nl: usize, c_r: &[usize]) -> bool {
    let j0 = j.saturating_sub(1);
    let j1 = (j + 1).min(k - 1);
    for j2 in j0..=j1 {
        if row_y_conflict(k, f, s_l, s_r, j, j2) && nl + c_r[j2] > k {
            return false;
        }
    }
    true
}

#[inline]
fn check_right_ok(k: usize, f: f64, s_l: usize, s_r: usize, j: usize, nr: usize, c_l: &[usize]) -> bool {
    let j0 = j.saturating_sub(1);
    let j1 = (j + 1).min(k - 1);
    for j1i in j0..=j1 {
        if row_y_conflict(k, f, s_l, s_r, j1i, j) && c_l[j1i] + nr > k {
            return false;
        }
    }
    true
}

/// Post-SA refinement for 1-band candidate: sweep `v0` & `deg`, then run exact HiGHS MILP upright refill
/// + 1 alternating tilted/MILP pass.
fn refine_1band_candidate(
    mip_ctx: &mut HighsMipCtx,
    u_sa: Vec<Square>,
    l_box: f64,
    base_deg: f64,
    base_v0: f64,
    iface_tol: f64,
    transpose: bool,
    tag: String,
) -> ForgeCandidate {
    let mut best_deg = base_deg;
    let mut best_v0 = base_v0;
    let mut best_t_cnt = 0usize;

    // Coarse-to-fine sweep around base_deg (+/- 0.4 in 0.1 steps) and v0 (20 values)
    for d_off in -4..=4 {
        let deg = base_deg + 0.1 * d_off as f64;
        if deg.abs() < 3.0 || deg.abs() > 44.9 {
            continue;
        }
        for iv in 0..20 {
            let v0 = iv as f64 * 0.05;
            let g = LaneGrid::new(l_box, deg, v0, iface_tol, transpose, None);
            let tc = g.count_avoiding(&u_sa);
            if tc > best_t_cnt {
                best_t_cnt = tc;
                best_deg = deg;
                best_v0 = v0;
            }
        }
    }

    let g_best = LaneGrid::new(l_box, best_deg, best_v0, iface_tol, transpose, None);
    let t_best = g_best.extract_squares_avoiding(&u_sa);

    let mut best_cand = {
        let mut sq = u_sa.clone();
        sq.extend_from_slice(&t_best);
        ForgeCandidate {
            u_cnt: u_sa.len(),
            t_cnt: t_best.len(),
            squares: sq,
            l_box,
            tag: tag.clone(),
        }
    };

    // Exact HiGHS 4-corner clique MILP upright refill around t_best
    let u_milp = milp_upright_refill(mip_ctx, &t_best, l_box, iface_tol);
    if u_milp.len() + t_best.len() >= best_cand.u_cnt + best_cand.t_cnt {
        let mut sq = u_milp.clone();
        sq.extend_from_slice(&t_best);
        best_cand = ForgeCandidate {
            u_cnt: u_milp.len(),
            t_cnt: t_best.len(),
            squares: sq,
            l_box,
            tag: format!("{}_m1", tag),
        };
    }

    // 1 alternating pass: re-pack tilted around u_milp, then MILP refill upright again
    if !u_milp.is_empty() {
        let mut best_t2_cnt = 0usize;
        let mut best_v02 = best_v0;
        let mut best_deg2 = best_deg;
        for d_off in -2..=2 {
            let deg = best_deg + 0.1 * d_off as f64;
            if deg.abs() < 3.0 || deg.abs() > 44.9 {
                continue;
            }
            for iv in 0..10 {
                let v0 = (best_v0 + iv as f64 * 0.1).rem_euclid(1.0);
                let g = LaneGrid::new(l_box, deg, v0, iface_tol, transpose, None);
                let tc = g.count_avoiding(&u_milp);
                if tc > best_t2_cnt {
                    best_t2_cnt = tc;
                    best_deg2 = deg;
                    best_v02 = v0;
                }
            }
        }
        let g2 = LaneGrid::new(l_box, best_deg2, best_v02, iface_tol, transpose, None);
        let t2 = g2.extract_squares_avoiding(&u_milp);
        let u2 = milp_upright_refill(mip_ctx, &t2, l_box, iface_tol);
        if u2.len() + t2.len() > best_cand.u_cnt + best_cand.t_cnt {
            let mut sq = u2.clone();
            sq.extend_from_slice(&t2);
            best_cand = ForgeCandidate {
                u_cnt: u2.len(),
                t_cnt: t2.len(),
                squares: sq,
                l_box,
                tag: format!("{}_m2", tag),
            };
        }
    }

    best_cand
}

/// Topology 1: 4-corner 1-band staircase SA with exact 1D sheared-lane void packing.
#[allow(clippy::too_many_arguments)]
pub fn forge_1band_sa(
    l_box: f64,
    deg: f64,
    v0: f64,
    s_l_init: usize,
    s_r_init: usize,
    init_shape: u8, // 0 = vert center, 1 = diag TL-BR, 2 = diag BL-TR
    transpose: bool,
    iface_tol: f64,
    min_tilt: usize,
    steps: usize,
    seed: u64,
) -> (usize, usize, Vec<usize>, Vec<usize>, usize, usize) {
    let k = (l_box + 1e-9).floor() as usize;
    let f = (l_box - k as f64).max(0.0);
    let grid = LaneGrid::new(l_box, deg, v0, iface_tol, transpose, None);
    let n_lanes = grid.num_lanes();

    let mut forb_l0: Vec<Vec<Vec<(usize, f64, f64)>>> = Vec::with_capacity(k);
    let mut forb_l1: Vec<Vec<Vec<(usize, f64, f64)>>> = Vec::with_capacity(k);
    let mut forb_r0: Vec<Vec<Vec<(usize, f64, f64)>>> = Vec::with_capacity(k);
    let mut forb_r1: Vec<Vec<Vec<(usize, f64, f64)>>> = Vec::with_capacity(k);
    for j in 0..k {
        let mut fl0 = Vec::with_capacity(k);
        let mut fl1 = Vec::with_capacity(k);
        let mut fr0 = Vec::with_capacity(k);
        let mut fr1 = Vec::with_capacity(k);
        for i in 0..k {
            fl0.push(grid.cell_forbs(i as f64 + 0.5, j as f64 + 0.5));
            fl1.push(grid.cell_forbs(i as f64 + 0.5, j as f64 + 0.5 + f));
            fr0.push(grid.cell_forbs(i as f64 + 0.5 + f, j as f64 + 0.5));
            fr1.push(grid.cell_forbs(i as f64 + 0.5 + f, j as f64 + 0.5 + f));
        }
        forb_l0.push(fl0);
        forb_l1.push(fl1);
        forb_r0.push(fr0);
        forb_r1.push(fr1);
    }

    let mut lane_forbs: Vec<Vec<(f64, f64)>> = vec![Vec::with_capacity(16); n_lanes];
    let mut lane_cnt = vec![0usize; n_lanes];
    let mut lane_frac = vec![0.0f64; n_lanes];
    let mut scratch = Vec::with_capacity(32);
    let mut t_cnt = 0usize;
    let mut frac_sum = 0.0f64;
    for li in 0..n_lanes {
        let (c, fr) = grid.eval_lane(li, &lane_forbs[li], &mut scratch);
        lane_cnt[li] = c;
        lane_frac[li] = fr;
        t_cnt += c;
        frac_sum += fr;
    }

    let mut s_l = s_l_init.min(k);
    let mut s_r = s_r_init.min(k);
    let mut c_l = vec![0usize; k];
    let mut c_r = vec![0usize; k];
    let mut u_cnt = 0usize;

    let band_w = ((k as f64 * 0.45).round() as usize).clamp(4, k.saturating_sub(2));
    for j in 0..k {
        let (nl, nr) = match init_shape {
            1 => {
                // Diagonal TL -> BR
                let center = (k as f64 - 1.0 - j as f64) + 0.5;
                let lo = (center - 0.5 * band_w as f64).round().max(0.0) as usize;
                let hi = (center + 0.5 * band_w as f64).round().min(k as f64) as usize;
                (lo.min(k), k.saturating_sub(hi).min(k))
            }
            2 => {
                // Diagonal BL -> TR
                let center = j as f64 + 0.5;
                let lo = (center - 0.5 * band_w as f64).round().max(0.0) as usize;
                let hi = (center + 0.5 * band_w as f64).round().min(k as f64) as usize;
                (lo.min(k), k.saturating_sub(hi).min(k))
            }
            _ => {
                let lo = (k.saturating_sub(band_w)) / 2;
                (lo, lo)
            }
        };
        let fl_row = if j >= s_l { &forb_l1[j] } else { &forb_l0[j] };
        let fr_row = if j >= s_r { &forb_r1[j] } else { &forb_r0[j] };
        for i in 0..nl {
            if check_left_ok(k, f, s_l, s_r, j, c_l[j] + 1, &c_r) {
                add_cell_to_lanes(&grid, &fl_row[i], &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                c_l[j] += 1;
                u_cnt += 1;
            }
        }
        for i in 0..nr {
            if check_right_ok(k, f, s_l, s_r, j, c_r[j] + 1, &c_l) {
                let col = k - 1 - i;
                add_cell_to_lanes(&grid, &fr_row[col], &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                c_r[j] += 1;
                u_cnt += 1;
            }
        }
    }

    let mut best_tot = u_cnt + t_cnt;
    let mut best_u = u_cnt;
    let mut best_t = t_cnt;
    let mut best_cl = c_l.clone();
    let mut best_cr = c_r.clone();
    let mut best_sl = s_l;
    let mut best_sr = s_r;
    let mut cur_e = best_tot as f64 + 0.14 * frac_sum;

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let t_start = 1.0f64;
    let t_ratio = 0.015f64 / t_start;
    let inv_steps = 1.0 / (steps.max(1) as f64);

    for step in 0..steps {
        let temp = t_start * t_ratio.powf(step as f64 * inv_steps);
        let mv: u32 = rng.gen_range(0..100);
        let old_e = cur_e;

        if mv < 55 {
            // Single-row grow/shrink
            let j = rng.gen_range(0..k);
            let is_right = rng.gen_bool(0.5);
            let grow = rng.gen_bool(0.5);
            if !is_right {
                if grow {
                    if c_l[j] >= k || !check_left_ok(k, f, s_l, s_r, j, c_l[j] + 1, &c_r) {
                        continue;
                    }
                    let fb = if j >= s_l { &forb_l1[j][c_l[j]] } else { &forb_l0[j][c_l[j]] };
                    add_cell_to_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    c_l[j] += 1;
                    u_cnt += 1;
                    if t_cnt < min_tilt {
                        c_l[j] -= 1;
                        u_cnt -= 1;
                        rem_cell_from_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                        continue;
                    }
                    let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                    if new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp() {
                        cur_e = new_e;
                    } else {
                        c_l[j] -= 1;
                        u_cnt -= 1;
                        rem_cell_from_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    }
                } else {
                    if c_l[j] == 0 {
                        continue;
                    }
                    c_l[j] -= 1;
                    u_cnt -= 1;
                    let fb = if j >= s_l { &forb_l1[j][c_l[j]] } else { &forb_l0[j][c_l[j]] };
                    rem_cell_from_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                    if new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp() {
                        cur_e = new_e;
                    } else {
                        add_cell_to_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                        c_l[j] += 1;
                        u_cnt += 1;
                    }
                }
            } else if grow {
                if c_r[j] >= k || !check_right_ok(k, f, s_l, s_r, j, c_r[j] + 1, &c_l) {
                    continue;
                }
                let col = k - 1 - c_r[j];
                let fb = if j >= s_r { &forb_r1[j][col] } else { &forb_r0[j][col] };
                add_cell_to_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                c_r[j] += 1;
                u_cnt += 1;
                if t_cnt < min_tilt {
                    c_r[j] -= 1;
                    u_cnt -= 1;
                    rem_cell_from_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    continue;
                }
                let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                if new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp() {
                    cur_e = new_e;
                } else {
                    c_r[j] -= 1;
                    u_cnt -= 1;
                    rem_cell_from_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                }
            } else {
                if c_r[j] == 0 {
                    continue;
                }
                c_r[j] -= 1;
                u_cnt -= 1;
                let col = k - 1 - c_r[j];
                let fb = if j >= s_r { &forb_r1[j][col] } else { &forb_r0[j][col] };
                rem_cell_from_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                if new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp() {
                    cur_e = new_e;
                } else {
                    add_cell_to_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    c_r[j] += 1;
                    u_cnt += 1;
                }
            }
        } else if mv < 75 {
            // Band slide: c_l[j] += 1, c_r[j] -= 1 or reverse
            let j = rng.gen_range(0..k);
            let slide_right = rng.gen_bool(0.5);
            if slide_right {
                if c_r[j] == 0 || c_l[j] >= k {
                    continue;
                }
                c_r[j] -= 1;
                if !check_left_ok(k, f, s_l, s_r, j, c_l[j] + 1, &c_r) {
                    c_r[j] += 1;
                    continue;
                }
                let col_r = k - 1 - c_r[j];
                let fb_r = if j >= s_r { &forb_r1[j][col_r] } else { &forb_r0[j][col_r] };
                let fb_l = if j >= s_l { &forb_l1[j][c_l[j]] } else { &forb_l0[j][c_l[j]] };
                rem_cell_from_lanes(&grid, fb_r, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                add_cell_to_lanes(&grid, fb_l, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                c_l[j] += 1;
                let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                if t_cnt >= min_tilt && (new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp()) {
                    cur_e = new_e;
                } else {
                    c_l[j] -= 1;
                    rem_cell_from_lanes(&grid, fb_l, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    add_cell_to_lanes(&grid, fb_r, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    c_r[j] += 1;
                }
            } else {
                if c_l[j] == 0 || c_r[j] >= k {
                    continue;
                }
                c_l[j] -= 1;
                if !check_right_ok(k, f, s_l, s_r, j, c_r[j] + 1, &c_l) {
                    c_l[j] += 1;
                    continue;
                }
                let fb_l = if j >= s_l { &forb_l1[j][c_l[j]] } else { &forb_l0[j][c_l[j]] };
                let col_r = k - 1 - c_r[j];
                let fb_r = if j >= s_r { &forb_r1[j][col_r] } else { &forb_r0[j][col_r] };
                rem_cell_from_lanes(&grid, fb_l, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                add_cell_to_lanes(&grid, fb_r, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                c_r[j] += 1;
                let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                if t_cnt >= min_tilt && (new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp()) {
                    cur_e = new_e;
                } else {
                    c_r[j] -= 1;
                    rem_cell_from_lanes(&grid, fb_r, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    add_cell_to_lanes(&grid, fb_l, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    c_l[j] += 1;
                }
            }
        } else if mv < 95 {
            // Multi-row block jog (len in 2..=5)
            let len = rng.gen_range(2..=5).min(k);
            let j0 = rng.gen_range(0..=(k - len));
            let is_right = rng.gen_bool(0.5);
            let grow = rng.gen_bool(0.5);
            if !is_right {
                if grow {
                    let mut ok = true;
                    for j in j0..(j0 + len) {
                        if c_l[j] >= k || !check_left_ok(k, f, s_l, s_r, j, c_l[j] + 1, &c_r) {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    for j in j0..(j0 + len) {
                        let fb = if j >= s_l { &forb_l1[j][c_l[j]] } else { &forb_l0[j][c_l[j]] };
                        add_cell_to_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                        c_l[j] += 1;
                        u_cnt += 1;
                    }
                    let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                    if t_cnt >= min_tilt && (new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp()) {
                        cur_e = new_e;
                    } else {
                        for j in j0..(j0 + len) {
                            c_l[j] -= 1;
                            u_cnt -= 1;
                            let fb = if j >= s_l { &forb_l1[j][c_l[j]] } else { &forb_l0[j][c_l[j]] };
                            rem_cell_from_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                        }
                    }
                } else {
                    if (j0..(j0 + len)).any(|j| c_l[j] == 0) {
                        continue;
                    }
                    for j in j0..(j0 + len) {
                        c_l[j] -= 1;
                        u_cnt -= 1;
                        let fb = if j >= s_l { &forb_l1[j][c_l[j]] } else { &forb_l0[j][c_l[j]] };
                        rem_cell_from_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    }
                    let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                    if new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp() {
                        cur_e = new_e;
                    } else {
                        for j in j0..(j0 + len) {
                            let fb = if j >= s_l { &forb_l1[j][c_l[j]] } else { &forb_l0[j][c_l[j]] };
                            add_cell_to_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                            c_l[j] += 1;
                            u_cnt += 1;
                        }
                    }
                }
            } else if grow {
                let mut ok = true;
                for j in j0..(j0 + len) {
                    if c_r[j] >= k || !check_right_ok(k, f, s_l, s_r, j, c_r[j] + 1, &c_l) {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    continue;
                }
                for j in j0..(j0 + len) {
                    let col = k - 1 - c_r[j];
                    let fb = if j >= s_r { &forb_r1[j][col] } else { &forb_r0[j][col] };
                    add_cell_to_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    c_r[j] += 1;
                    u_cnt += 1;
                }
                let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                if t_cnt >= min_tilt && (new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp()) {
                    cur_e = new_e;
                } else {
                    for j in j0..(j0 + len) {
                        c_r[j] -= 1;
                        u_cnt -= 1;
                        let col = k - 1 - c_r[j];
                        let fb = if j >= s_r { &forb_r1[j][col] } else { &forb_r0[j][col] };
                        rem_cell_from_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    }
                }
            } else {
                if (j0..(j0 + len)).any(|j| c_r[j] == 0) {
                    continue;
                }
                for j in j0..(j0 + len) {
                    c_r[j] -= 1;
                    u_cnt -= 1;
                    let col = k - 1 - c_r[j];
                    let fb = if j >= s_r { &forb_r1[j][col] } else { &forb_r0[j][col] };
                    rem_cell_from_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                }
                let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                if new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp() {
                    cur_e = new_e;
                } else {
                    for j in j0..(j0 + len) {
                        let col = k - 1 - c_r[j];
                        let fb = if j >= s_r { &forb_r1[j][col] } else { &forb_r0[j][col] };
                        add_cell_to_lanes(&grid, fb, &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                        c_r[j] += 1;
                        u_cnt += 1;
                    }
                }
            }
        } else {
            // Anchor-split nudge: s_l ± 1 or s_r ± 1
            let is_right = rng.gen_bool(0.5);
            let inc = rng.gen_bool(0.5);
            if !is_right {
                let new_sl = if inc {
                    if s_l >= k { continue; }
                    s_l + 1
                } else {
                    if s_l == 0 { continue; }
                    s_l - 1
                };
                let row = if inc { s_l } else { s_l - 1 };
                if !check_left_ok(k, f, new_sl, s_r, row, c_l[row], &c_r) {
                    continue;
                }
                let (old_tab, new_tab) = if inc { (&forb_l1[row], &forb_l0[row]) } else { (&forb_l0[row], &forb_l1[row]) };
                for i in 0..c_l[row] {
                    rem_cell_from_lanes(&grid, &old_tab[i], &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                }
                for i in 0..c_l[row] {
                    add_cell_to_lanes(&grid, &new_tab[i], &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                }
                let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                if t_cnt >= min_tilt && (new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp()) {
                    s_l = new_sl;
                    cur_e = new_e;
                } else {
                    for i in 0..c_l[row] {
                        rem_cell_from_lanes(&grid, &new_tab[i], &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    }
                    for i in 0..c_l[row] {
                        add_cell_to_lanes(&grid, &old_tab[i], &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    }
                }
            } else {
                let new_sr = if inc {
                    if s_r >= k { continue; }
                    s_r + 1
                } else {
                    if s_r == 0 { continue; }
                    s_r - 1
                };
                let row = if inc { s_r } else { s_r - 1 };
                if !check_right_ok(k, f, s_l, new_sr, row, c_r[row], &c_l) {
                    continue;
                }
                let (old_tab, new_tab) = if inc { (&forb_r1[row], &forb_r0[row]) } else { (&forb_r0[row], &forb_r1[row]) };
                for m in 0..c_r[row] {
                    let col = k - 1 - m;
                    rem_cell_from_lanes(&grid, &old_tab[col], &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                }
                for m in 0..c_r[row] {
                    let col = k - 1 - m;
                    add_cell_to_lanes(&grid, &new_tab[col], &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                }
                let new_e = (u_cnt + t_cnt) as f64 + 0.14 * frac_sum;
                if t_cnt >= min_tilt && (new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp()) {
                    s_r = new_sr;
                    cur_e = new_e;
                } else {
                    for m in 0..c_r[row] {
                        let col = k - 1 - m;
                        rem_cell_from_lanes(&grid, &new_tab[col], &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    }
                    for m in 0..c_r[row] {
                        let col = k - 1 - m;
                        add_cell_to_lanes(&grid, &old_tab[col], &mut lane_forbs, &mut lane_cnt, &mut lane_frac, &mut t_cnt, &mut frac_sum, &mut scratch);
                    }
                }
            }
        }

        let tot = u_cnt + t_cnt;
        if tot > best_tot {
            best_tot = tot;
            best_u = u_cnt;
            best_t = t_cnt;
            best_cl.copy_from_slice(&c_l);
            best_cr.copy_from_slice(&c_r);
            best_sl = s_l;
            best_sr = s_r;
        }
    }

    (best_u, best_t, best_cl, best_cr, best_sl, best_sr)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoBandMode {
    LSame,
    LOpp,
    OppCor,
}

impl TwoBandMode {
    fn tag(self) -> &'static str {
        match self {
            TwoBandMode::LSame => "ls",
            TwoBandMode::LOpp => "lo",
            TwoBandMode::OppCor => "oc",
        }
    }
}

/// Build the two separated `LaneGrid`s for a 2-band mode with optional seam overlap `relax`.
fn build_2band_grids(
    l_box: f64,
    mode: TwoBandMode,
    deg1: f64,
    v01: f64,
    deg2: f64,
    v02: f64,
    c_seam: f64,
    relax: f64,
    iface_tol: f64,
) -> (LaneGrid, LaneGrid) {
    // During SA (`relax < 0` gives true non-overlapping seam buffer), keep center-to-center distance >= sqrt(2) across diagonal seam!
    let r_eff = relax;
    match mode {
        TwoBandMode::LSame | TwoBandMode::LOpp => {
            // Normal is (1, -1) with length sqrt(2); shift each half-plane inward by `-r_eff`
            let g1 = LaneGrid::new(
                l_box,
                deg1,
                v01,
                iface_tol,
                false,
                Some((1.0, -1.0, -c_seam + r_eff)),
            );
            let g2 = LaneGrid::new(
                l_box,
                deg2,
                v02,
                iface_tol,
                true,
                Some((1.0, -1.0, c_seam + r_eff)),
            );
            (g1, g2)
        }
        TwoBandMode::OppCor => {
            let g1 = LaneGrid::new(
                l_box,
                deg1,
                v01,
                iface_tol,
                false,
                Some((1.0, 1.0, l_box + c_seam + r_eff)),
            );
            let g2 = LaneGrid::new(
                l_box,
                deg2,
                v02,
                iface_tol,
                false,
                Some((-1.0, -1.0, -(l_box + c_seam) + r_eff)),
            );
            (g1, g2)
        }
    }
}

/// Topology 2: Dual-band L-shape / opposite-corner staircase SA + exact Bipartite Seam MIS + HiGHS MILP refill.
#[allow(clippy::too_many_arguments)]
pub fn forge_2band_sa_and_refine(
    mip_ctx: &mut HighsMipCtx,
    l_box: f64,
    mode: TwoBandMode,
    deg1: f64,
    v01: f64,
    deg2: f64,
    v02: f64,
    c_seam: f64,
    iface_tol: f64,
    steps: usize,
    seed: u64,
) -> (usize, ForgeCandidate) {
    let k = (l_box + 1e-9).floor() as usize;
    let f = (l_box - k as f64).max(0.0);
    // Strict non-overlapping seam buffer during SA: |a*x+b*y - c| >= 0.72 * sqrt(2) => separation >= 1.44 across seam!
    let (g1, g2) = build_2band_grids(l_box, mode, deg1, v01, deg2, v02, c_seam, -1.02, iface_tol);
    let n1 = g1.num_lanes();
    let n2 = g2.num_lanes();

    let s_l = if mode == TwoBandMode::OppCor { k / 2 } else { k };
    let s_r = 0usize;

    let mut forb_l_1: Vec<Vec<Vec<(usize, f64, f64)>>> = Vec::with_capacity(k);
    let mut forb_l_2: Vec<Vec<Vec<(usize, f64, f64)>>> = Vec::with_capacity(k);
    let mut forb_r_1: Vec<Vec<Vec<(usize, f64, f64)>>> = Vec::with_capacity(k);
    let mut forb_r_2: Vec<Vec<Vec<(usize, f64, f64)>>> = Vec::with_capacity(k);
    for j in 0..k {
        let yl = j as f64 + 0.5 + if j >= s_l { f } else { 0.0 };
        let yr = j as f64 + 0.5 + if j >= s_r { f } else { 0.0 };
        let mut fl1 = Vec::with_capacity(k);
        let mut fl2 = Vec::with_capacity(k);
        let mut fr1 = Vec::with_capacity(k);
        let mut fr2 = Vec::with_capacity(k);
        for i in 0..k {
            let xl = i as f64 + 0.5;
            let xr = i as f64 + 0.5 + f;
            fl1.push(if g1.transpose { g1.cell_forbs(yl, xl) } else { g1.cell_forbs(xl, yl) });
            fl2.push(if g2.transpose { g2.cell_forbs(yl, xl) } else { g2.cell_forbs(xl, yl) });
            fr1.push(if g1.transpose { g1.cell_forbs(yr, xr) } else { g1.cell_forbs(xr, yr) });
            fr2.push(if g2.transpose { g2.cell_forbs(yr, xr) } else { g2.cell_forbs(xr, yr) });
        }
        forb_l_1.push(fl1);
        forb_l_2.push(fl2);
        forb_r_1.push(fr1);
        forb_r_2.push(fr2);
    }

    let mut lf1: Vec<Vec<(f64, f64)>> = vec![Vec::with_capacity(16); n1];
    let mut lc1 = vec![0usize; n1];
    let mut lfr1 = vec![0.0f64; n1];
    let mut t1_cnt = 0usize;
    let mut fs1 = 0.0f64;
    let mut lf2: Vec<Vec<(f64, f64)>> = vec![Vec::with_capacity(16); n2];
    let mut lc2 = vec![0usize; n2];
    let mut lfr2 = vec![0.0f64; n2];
    let mut t2_cnt = 0usize;
    let mut fs2 = 0.0f64;
    let mut scratch = Vec::with_capacity(32);

    for li in 0..n1 {
        let (c, fr) = g1.eval_lane(li, &lf1[li], &mut scratch);
        lc1[li] = c;
        lfr1[li] = fr;
        t1_cnt += c;
        fs1 += fr;
    }
    for li in 0..n2 {
        let (c, fr) = g2.eval_lane(li, &lf2[li], &mut scratch);
        lc2[li] = c;
        lfr2[li] = fr;
        t2_cnt += c;
        fs2 += fr;
    }

    let mut c_l = vec![0usize; k];
    let mut c_r = vec![0usize; k];
    let mut u_cnt = 0usize;

    // Seed upright staircases sensibly for each 2-band geometry
    match mode {
        TwoBandMode::LSame | TwoBandMode::LOpp => {
            let arm = (k / 3).max(5);
            for j in arm..k {
                let nr = k.saturating_sub(arm);
                for m in 0..nr {
                    if check_right_ok(k, f, s_l, s_r, j, c_r[j] + 1, &c_l) {
                        let col = k - 1 - m;
                        add_cell_to_lanes(&g1, &forb_r_1[j][col], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                        add_cell_to_lanes(&g2, &forb_r_2[j][col], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
                        c_r[j] += 1;
                        u_cnt += 1;
                    }
                }
            }
        }
        TwoBandMode::OppCor => {
            for j in 0..k {
                if j < k / 2 {
                    let nl = (k / 2 + 2).min(k);
                    for i in 0..nl {
                        if check_left_ok(k, f, s_l, s_r, j, c_l[j] + 1, &c_r) {
                            add_cell_to_lanes(&g1, &forb_l_1[j][i], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                            add_cell_to_lanes(&g2, &forb_l_2[j][i], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
                            c_l[j] += 1;
                            u_cnt += 1;
                        }
                    }
                } else {
                    let nr = (k / 2 + 2).min(k);
                    for m in 0..nr {
                        if check_right_ok(k, f, s_l, s_r, j, c_r[j] + 1, &c_l) {
                            let col = k - 1 - m;
                            add_cell_to_lanes(&g1, &forb_r_1[j][col], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                            add_cell_to_lanes(&g2, &forb_r_2[j][col], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
                            c_r[j] += 1;
                            u_cnt += 1;
                        }
                    }
                }
            }
        }
    }

    let min_each = 16usize;
    let mut best_tot = u_cnt + t1_cnt + t2_cnt;
    let mut best_cl = c_l.clone();
    let mut best_cr = c_r.clone();
    let mut cur_e = best_tot as f64 + 0.14 * (fs1 + fs2);

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let t_start = 1.0f64;
    let t_ratio = 0.015f64 / t_start;
    let inv_steps = 1.0 / (steps.max(1) as f64);

    for step in 0..steps {
        let temp = t_start * t_ratio.powf(step as f64 * inv_steps);
        let old_e = cur_e;
        let is_block = rng.gen_range(0..100) < 25;
        let len = if is_block { rng.gen_range(2..=4).min(k) } else { 1 };
        let j0 = rng.gen_range(0..=(k - len));
        let is_right = if mode == TwoBandMode::OppCor {
            rng.gen_bool(0.5)
        } else {
            rng.gen_bool(0.85)
        };
        let grow = rng.gen_bool(0.5);

        if !is_right {
            if grow {
                if (j0..(j0 + len)).any(|j| c_l[j] >= k || !check_left_ok(k, f, s_l, s_r, j, c_l[j] + 1, &c_r)) {
                    continue;
                }
                for j in j0..(j0 + len) {
                    let i = c_l[j];
                    add_cell_to_lanes(&g1, &forb_l_1[j][i], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                    add_cell_to_lanes(&g2, &forb_l_2[j][i], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
                    c_l[j] += 1;
                    u_cnt += 1;
                }
                let new_e = (u_cnt + t1_cnt + t2_cnt) as f64 + 0.14 * (fs1 + fs2);
                if t1_cnt >= min_each && t2_cnt >= min_each && (new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp()) {
                    cur_e = new_e;
                } else {
                    for j in j0..(j0 + len) {
                        c_l[j] -= 1;
                        u_cnt -= 1;
                        let i = c_l[j];
                        rem_cell_from_lanes(&g1, &forb_l_1[j][i], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                        rem_cell_from_lanes(&g2, &forb_l_2[j][i], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
                    }
                }
            } else {
                if (j0..(j0 + len)).any(|j| c_l[j] == 0) {
                    continue;
                }
                for j in j0..(j0 + len) {
                    c_l[j] -= 1;
                    u_cnt -= 1;
                    let i = c_l[j];
                    rem_cell_from_lanes(&g1, &forb_l_1[j][i], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                    rem_cell_from_lanes(&g2, &forb_l_2[j][i], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
                }
                let new_e = (u_cnt + t1_cnt + t2_cnt) as f64 + 0.14 * (fs1 + fs2);
                if new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp() {
                    cur_e = new_e;
                } else {
                    for j in j0..(j0 + len) {
                        let i = c_l[j];
                        add_cell_to_lanes(&g1, &forb_l_1[j][i], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                        add_cell_to_lanes(&g2, &forb_l_2[j][i], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
                        c_l[j] += 1;
                        u_cnt += 1;
                    }
                }
            }
        } else if grow {
            if (j0..(j0 + len)).any(|j| c_r[j] >= k || !check_right_ok(k, f, s_l, s_r, j, c_r[j] + 1, &c_l)) {
                continue;
            }
            for j in j0..(j0 + len) {
                let col = k - 1 - c_r[j];
                add_cell_to_lanes(&g1, &forb_r_1[j][col], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                add_cell_to_lanes(&g2, &forb_r_2[j][col], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
                c_r[j] += 1;
                u_cnt += 1;
            }
            let new_e = (u_cnt + t1_cnt + t2_cnt) as f64 + 0.14 * (fs1 + fs2);
            if t1_cnt >= min_each && t2_cnt >= min_each && (new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp()) {
                cur_e = new_e;
            } else {
                for j in j0..(j0 + len) {
                    c_r[j] -= 1;
                    u_cnt -= 1;
                    let col = k - 1 - c_r[j];
                    rem_cell_from_lanes(&g1, &forb_r_1[j][col], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                    rem_cell_from_lanes(&g2, &forb_r_2[j][col], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
                }
            }
        } else {
            if (j0..(j0 + len)).any(|j| c_r[j] == 0) {
                continue;
            }
            for j in j0..(j0 + len) {
                c_r[j] -= 1;
                u_cnt -= 1;
                let col = k - 1 - c_r[j];
                rem_cell_from_lanes(&g1, &forb_r_1[j][col], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                rem_cell_from_lanes(&g2, &forb_r_2[j][col], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
            }
            let new_e = (u_cnt + t1_cnt + t2_cnt) as f64 + 0.14 * (fs1 + fs2);
            if new_e >= old_e || rng.gen::<f64>() < ((new_e - old_e) / temp).exp() {
                cur_e = new_e;
            } else {
                for j in j0..(j0 + len) {
                    let col = k - 1 - c_r[j];
                    add_cell_to_lanes(&g1, &forb_r_1[j][col], &mut lf1, &mut lc1, &mut lfr1, &mut t1_cnt, &mut fs1, &mut scratch);
                    add_cell_to_lanes(&g2, &forb_r_2[j][col], &mut lf2, &mut lc2, &mut lfr2, &mut t2_cnt, &mut fs2, &mut scratch);
                    c_r[j] += 1;
                    u_cnt += 1;
                }
            }
        }

        let tot = u_cnt + t1_cnt + t2_cnt;
        if tot > best_tot {
            best_tot = tot;
            best_cl.copy_from_slice(&c_l);
            best_cr.copy_from_slice(&c_r);
        }
    }

    let u_sa = make_upright_squares(k, f, &best_cl, &best_cr, s_l, s_r, false);

    // Exact seam resolution: relax seam by +2.2, extract both bands, Hopcroft-Karp Bipartite MIS, then HiGHS MILP upright refill!
    // ALWAYS return the seam-resolved MIS candidate (never an unresolved overlapping SA union!).
    let (g1_rel, g2_rel) = build_2band_grids(l_box, mode, deg1, v01, deg2, v02, c_seam, 2.2, iface_tol);
    let t1_rel = g1_rel.extract_squares_avoiding(&u_sa);
    let t2_rel = g2_rel.extract_squares_avoiding(&u_sa);
    let side_check = (1.0 - iface_tol).max(0.5);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); t1_rel.len()];
    let mut g2_map: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(t2_rel.len());
    for (bi, b) in t2_rel.iter().enumerate() {
        g2_map
            .entry(((b.x / 1.5).floor() as i32, (b.y / 1.5).floor() as i32))
            .or_default()
            .push(bi);
    }
    for (ai, &a) in t1_rel.iter().enumerate() {
        let gx = (a.x / 1.5).floor() as i32;
        let gy = (a.y / 1.5).floor() as i32;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = g2_map.get(&(gx + dx, gy + dy)) {
                    for &bi in bucket {
                        let b = t2_rel[bi];
                        if (a.x - b.x).abs() < 1.45 && (a.y - b.y).abs() < 1.45 {
                            if sat_overlap_exact(a, b, side_check) > 0.0 {
                                adj[ai].push(bi);
                            }
                        }
                    }
                }
            }
        }
    }
    let (keep_a, keep_b) = bipartite_mis(t1_rel.len(), t2_rel.len(), &adj);
    let mut t_merged = Vec::with_capacity(keep_a.len() + keep_b.len());
    for ai in keep_a {
        t_merged.push(t1_rel[ai]);
    }
    for bi in keep_b {
        t_merged.push(t2_rel[bi]);
    }

    let u_milp = milp_upright_refill(mip_ctx, &t_merged, l_box, iface_tol);
    let mut best_cand = {
        let mut sq = u_milp.clone();
        sq.extend_from_slice(&t_merged);
        ForgeCandidate {
            u_cnt: u_milp.len(),
            t_cnt: t_merged.len(),
            squares: sq,
            l_box,
            tag: format!("2b_{}_mis_d{:.1}_{:.1}_s{:.1}", mode.tag(), deg1, deg2, c_seam),
        }
    };
    // Also compare pure SA uprights + strict-buffer non-overlapping T_1 ∪ T_2
    let t1_sa = g1.extract_squares_avoiding(&u_sa);
    let t2_sa = g2.extract_squares_avoiding(&u_sa);
    if u_sa.len() + t1_sa.len() + t2_sa.len() > best_cand.u_cnt + best_cand.t_cnt {
        let mut sq = u_sa.clone();
        sq.extend_from_slice(&t1_sa);
        sq.extend_from_slice(&t2_sa);
        best_cand = ForgeCandidate {
            u_cnt: u_sa.len(),
            t_cnt: t1_sa.len() + t2_sa.len(),
            squares: sq,
            l_box,
            tag: format!("2b_{}_buf_d{:.1}_{:.1}_s{:.1}", mode.tag(), deg1, deg2, c_seam),
        };
    }

    let resolved_tot = best_cand.u_cnt + best_cand.t_cnt;
    (resolved_tot, best_cand)
}

/// Drop `drop_n` squares with largest total pairwise overlap (tie-broken by max boundary protrusion).
fn prune_to_n(mut squares: Vec<Square>, n: usize, l_box: f64) -> Vec<Square> {
    while squares.len() > n {
        let m = squares.len();
        let (min_x, min_y, max_x, max_y) = bounding_box(&squares);
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        let half = 0.5 * l_box;
        let mut worst_i = 0usize;
        let mut worst_score = f64::NEG_INFINITY;

        for i in 0..m {
            let a = squares[i];
            let mut ov_sum = 0.0;
            for j in 0..m {
                if i == j {
                    continue;
                }
                let b = squares[j];
                if (a.x - b.x).abs() < 1.45 && (a.y - b.y).abs() < 1.45 {
                    let ov = sat_overlap_exact(a, b, 1.0);
                    if ov > 0.0 {
                        ov_sum += ov;
                    }
                }
            }
            let r = 0.5 * (a.angle.cos().abs() + a.angle.sin().abs());
            let prot = ((a.x + r) - (cx + half))
                .max((cx - half) - (a.x - r))
                .max((a.y + r) - (cy + half))
                .max((cy - half) - (a.y - r))
                .max(0.0);
            let sc = ov_sum * 100.0 + prot;
            if sc > worst_score {
                worst_score = sc;
                worst_i = i;
            }
        }
        squares.swap_remove(worst_i);
    }
    squares
}

/// Zero-inflation direct SLP first, then gentle fixed-L L-BFGS (+0.003/+0.008) fallback -> SLP.
/// Returns `Some((polished_packing, final_l))` strictly when `ov <= 0.0 && l < cur_l`.
fn gentle_untangle_and_compact(
    slp_ctx: &mut HighsCtx,
    lbfgs: &mut Lbfgs,
    cand: &ForgeCandidate,
    n: usize,
    cur_l: f64,
    clearance: f64,
) -> Option<(Packing, f64, bool)> {
    let total = cand.squares.len();
    if total + 1 < n {
        return None;
    }
    let mut sq = cand.squares.clone();
    if total == n - 1 {
        let mut p_tmp = Packing {
            n: sq.len(),
            squares: sq,
        };
        center_packing(&mut p_tmp);
        let voids = find_top_voids(&p_tmp, cand.l_box, 0.25, 1);
        let (_dist, vx, vy) = voids.first().copied().unwrap_or((0.0, 0.0, 0.0));
        p_tmp.squares.push(Square {
            x: vx,
            y: vy,
            angle: 0.0,
        });
        sq = p_tmp.squares;
    } else if total > n {
        sq = prune_to_n(sq, n, cand.l_box);
    }

    let mut p0 = Packing { n, squares: sq };
    center_packing(&mut p0);

    // 1) Zero-inflation direct SLP first
    let mut best_feasible: Option<(Packing, f64)> = None;
    if let Some(res) = slp_compact_with_ctx(slp_ctx, &p0, 0.0, 90, 0.02, 1e-11) {
        if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
            best_feasible = Some((res.packing, res.l_side));
        }
    }

    // 2) Gentle L-BFGS fallback ONLY if direct SLP didn't beat cur_l
    let need_fb = match &best_feasible {
        Some((_, l)) => *l >= cur_l - 1e-9,
        None => true,
    };
    if need_fb {
        let params = EnergyParams {
            clearance: 1e-4,
            eps_abs: 1e-6,
            tau_smin: 1e-4,
            wall_weight: 2.0,
            pair_weight: 1.0,
        };
        for &pad in &[0.003, 0.008] {
            let l_try = cand.l_box + pad;
            let mut can0 = p0.clone();
            can0.canonicalize();
            let mut x = can0.to_vec();
            lbfgs.minimize_fixed_l(&mut x, n, l_try, &params, 140, 1e-10);
            let mut relaxed = Packing::from_vec(n, &x);
            center_packing(&mut relaxed);
            if let Some(res) = slp_compact_with_ctx(slp_ctx, &relaxed, 0.0, 90, 0.02, 1e-11) {
                if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
                    let take = match &best_feasible {
                        Some((_, bl)) => res.l_side < *bl,
                        None => true,
                    };
                    if take {
                        best_feasible = Some((res.packing, res.l_side));
                    }
                    if res.l_side < cur_l - 1e-9 {
                        break;
                    }
                }
            }
        }
    }

    let (p_feas, l_feas) = best_feasible?;
    if l_feas < cur_l - 1e-9 {
        if let Some(pol) = slp_polish(&p_feas, clearance) {
            if max_overlap(&pol.packing.squares, 0.0) <= 0.0 && pol.l_side < cur_l - 1e-10 {
                return Some((pol.packing, pol.l_side, true));
            }
        }
    }
    Some((p_feas, l_feas, false))
}

fn load_pub_best(path: &Path) -> Result<Vec<f64>, String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("read pub-best {}: {}", path.display(), e))?;
    let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| format!("parse pub-best: {}", e))?;
    let arr = v.as_array().ok_or("pub-best is not JSON array")?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = if let Some(num) = item.as_f64() {
            num
        } else if let Some(s) = item.as_str() {
            s.parse::<f64>().unwrap_or(f64::NAN)
        } else {
            f64::NAN
        };
        out.push(f);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn export_smlt_file(
    path: &Path,
    n: usize,
    cands_1b: &[ForgeCandidate],
    cands_2b: &[ForgeCandidate],
    max_export: usize,
) -> Result<usize, String> {
    let half = max_export / 2;
    let mut picked: Vec<&ForgeCandidate> = Vec::with_capacity(max_export);
    picked.extend(cands_1b.iter().take(half));
    picked.extend(cands_2b.iter().take(max_export.saturating_sub(picked.len())));
    if picked.len() < max_export {
        let used_1b = cands_1b.len().min(half);
        picked.extend(
            cands_1b
                .iter()
                .skip(used_1b)
                .take(max_export - picked.len()),
        );
    }
    if picked.len() < max_export {
        let used_2b = cands_2b.len().min(max_export.saturating_sub(cands_1b.len().min(half)));
        picked.extend(
            cands_2b
                .iter()
                .skip(used_2b)
                .take(max_export - picked.len()),
        );
    }

    let mut bytes = Vec::with_capacity(12 + picked.len() * n * 12);
    bytes.extend_from_slice(&0x534D_4C54u32.to_le_bytes());
    bytes.extend_from_slice(&(n as u32).to_le_bytes());
    bytes.extend_from_slice(&(picked.len() as u32).to_le_bytes());

    for cand in &picked {
        let mut sq = cand.squares.clone();
        if sq.len() > n {
            sq = prune_to_n(sq, n, cand.l_box);
        } else if sq.len() < n {
            let need = n - sq.len();
            let mut p_tmp = Packing {
                n: sq.len(),
                squares: sq,
            };
            center_packing(&mut p_tmp);
            let voids = find_top_voids(&p_tmp, cand.l_box, 0.25, need);
            for k in 0..need {
                let (_dist, vx, vy) = voids.get(k).copied().unwrap_or((0.0, 0.0, 0.0));
                p_tmp.squares.push(Square {
                    x: vx,
                    y: vy,
                    angle: 0.0,
                });
            }
            sq = p_tmp.squares;
        }
        let mut p = Packing { n, squares: sq };
        p.canonicalize();
        for s in &p.squares {
            bytes.extend_from_slice(&(s.x as f32).to_le_bytes());
            bytes.extend_from_slice(&(s.y as f32).to_le_bytes());
            bytes.extend_from_slice(&(s.angle as f32).to_le_bytes());
        }
    }

    fs::write(path, &bytes).map_err(|e| format!("write smlt {}: {}", path.display(), e))?;
    Ok(picked.len())
}

#[allow(clippy::too_many_arguments)]
pub fn run_forge(
    store_dir: &Path,
    pub_best_path: &Path,
    target_ns: &[usize],
    mode: &str,
    steps: usize,
    max_slp: usize,
    threads: usize,
    clearance: f64,
    export_smlt: Option<&Path>,
    out_jsonl: &Path,
) -> Result<(), String> {
    let store = load_all_store(store_dir);
    let pub_best = load_pub_best(pub_best_path)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon build: {}", e))?;

    let do_1b = mode == "both" || mode == "1b";
    let do_2b = mode == "both" || mode == "2b";

    for &n in target_ns {
        if n == 0 || n >= store.len() {
            continue;
        }
        let Some((_, cur_l)) = &store[n] else {
            continue;
        };
        let cur_l = *cur_l;
        let pub_l = pub_best.get(n - 1).copied().filter(|x| x.is_finite()).unwrap_or(cur_l);
        let t_n = Instant::now();

        let l_targets = if pub_l < cur_l - 1e-6 {
            vec![pub_l, 0.5 * (pub_l + cur_l)]
        } else {
            vec![cur_l - 0.002]
        };
        let k = (pub_l + 1e-9).floor() as usize;
        let min_tilt = (k * 3).max(24).min(n / 2);

        // Build 1B job descriptors
        let mut jobs_1b: Vec<(f64, f64, f64, usize, usize, u8, bool, f64, u64)> = Vec::new();
        if do_1b {
            let degs: [f64; 16] = [
                19.0, 21.0, 22.5, 23.5, 26.0, 27.5, 31.0, 35.5,
                39.0, 42.5, 44.2, -21.5, -24.0, -26.5, -36.5, -43.5,
            ];
            let splits = [(0, k), (k / 4, (3 * k) / 4), (k / 2, k / 2), (k, 0)];
            let v0s: [f64; 4] = [0.0, 0.25, 0.5, 0.75];
            let mut jid = 0u64;
            for &lt in &l_targets {
                for &tol in &[0.020, 0.035, 0.048] {
                    for &deg in &degs {
                        for &(sl, sr) in &splits {
                            let shape = if deg.abs() >= 25.5 { 1 } else { 0 };
                            let trans = (jid & 1) == 1;
                            let v0 = v0s[(jid as usize) % v0s.len()];
                            jobs_1b.push((
                                lt,
                                deg,
                                v0,
                                sl,
                                sr,
                                shape,
                                trans,
                                tol,
                                (n as u64) * 1_000_003 + jid * 7919 + 17,
                            ));
                            jid += 1;
                        }
                    }
                }
            }
        }

        // Build 2B job descriptors
        let mut jobs_2b: Vec<(f64, TwoBandMode, f64, f64, f64, f64, f64, f64, u64)> = Vec::new();
        if do_2b && k >= 12 {
            let configs: &[(TwoBandMode, f64, f64, f64)] = &[
                (TwoBandMode::LSame, 21.0, 21.0, -2.0),
                (TwoBandMode::LSame, 22.5, 22.5, 0.0),
                (TwoBandMode::LSame, 23.5, 21.0, 2.0),
                (TwoBandMode::LSame, -21.0, -21.0, 0.0),
                (TwoBandMode::LOpp, 20.5, -21.5, 0.0),
                (TwoBandMode::LOpp, 22.5, -23.5, -1.5),
                (TwoBandMode::LOpp, 19.0, -24.0, 1.5),
                (TwoBandMode::LOpp, -20.5, 21.5, 0.0),
                (TwoBandMode::OppCor, 23.0, -23.0, 0.0),
                (TwoBandMode::OppCor, 25.0, -25.0, -1.5),
                (TwoBandMode::OppCor, 22.0, 22.0, 1.5),
                (TwoBandMode::OppCor, -23.5, 23.5, 0.0),
            ];
            let v0s: [f64; 3] = [0.0, 0.33, 0.66];
            let mut jid = 0u64;
            for &lt in &l_targets {
                for &tol in &[0.020, 0.035, 0.048] {
                    for &(bm, d1, d2, cs) in configs {
                        for &v01 in &v0s {
                            let v02 = (v01 + 0.5).rem_euclid(1.0);
                            jobs_2b.push((
                                lt,
                                bm,
                                d1,
                                v01,
                                d2,
                                v02,
                                cs,
                                tol,
                                (n as u64) * 2_000_033 + jid * 6551 + 31,
                            ));
                            jid += 1;
                        }
                    }
                }
            }
        }

        // Phase 1: Parallel 1B SA screening (keep top staircases for MILP refinement)
        let mut cands_1b: Vec<ForgeCandidate> = Vec::new();
        let mut best_1b_sa = 0usize;
        if !jobs_1b.is_empty() {
            let mut sa_res: Vec<(usize, f64, f64, f64, f64, bool, Vec<usize>, Vec<usize>, usize, usize)> = pool.install(|| {
                jobs_1b
                    .par_iter()
                    .map(|&(lt, deg, v0, sl, sr, shape, trans, tol, seed)| {
                        let (bu, bt, bcl, bcr, bsl, bsr) =
                            forge_1band_sa(lt, deg, v0, sl, sr, shape, trans, tol, min_tilt, steps, seed);
                        (bu + bt, lt, deg, v0, tol, trans, bcl, bcr, bsl, bsr)
                    })
                    .collect()
            });
            sa_res.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            best_1b_sa = sa_res.first().map(|x| x.0).unwrap_or(0);
            let keep_refine = sa_res.len().min(max_slp.max(16));
            let top_slice = &sa_res[..keep_refine];

            cands_1b = pool.install(|| {
                top_slice
                    .par_iter()
                    .map_init(
                        || HighsMipCtx::new(1.5),
                        |mip_ctx, &(tot, lt, deg, v0, tol, trans, ref bcl, ref bcr, bsl, bsr)| {
                            let kk = (lt + 1e-9).floor() as usize;
                            let ff = (lt - kk as f64).max(0.0);
                            let u_sa = make_upright_squares(kk, ff, bcl, bcr, bsl, bsr, trans);
                            let tag = format!("1b_d{:.1}_t{:.3}_sa{}", deg, tol, tot);
                            refine_1band_candidate(mip_ctx, u_sa, lt, deg, v0, tol, trans, tag)
                        },
                    )
                    .collect()
            });
        }

        // Phase 2: Parallel 2B SA + exact Bipartite Seam MIS + HiGHS MILP refill
        let mut cands_2b: Vec<ForgeCandidate> = Vec::new();
        let mut best_2b_sa = 0usize;
        if !jobs_2b.is_empty() {
            let res_2b: Vec<(usize, ForgeCandidate)> = pool.install(|| {
                jobs_2b
                    .par_iter()
                    .map_init(
                        || HighsMipCtx::new(1.5),
                        |mip_ctx, &(lt, bm, d1, v01, d2, v02, cs, tol, seed)| {
                            forge_2band_sa_and_refine(
                                mip_ctx,
                                lt,
                                bm,
                                d1,
                                v01,
                                d2,
                                v02,
                                cs,
                                tol,
                                (steps * 2) / 3,
                                seed,
                            )
                        },
                    )
                    .collect()
            });
            for (bt, c) in res_2b {
                if bt > best_2b_sa {
                    best_2b_sa = bt;
                }
                cands_2b.push(c);
            }
        }

        let best_1b = cands_1b.iter().map(|c| c.squares.len()).max().unwrap_or(best_1b_sa);
        let best_2b = cands_2b.iter().map(|c| c.squares.len()).max().unwrap_or(best_2b_sa);

        // Select balanced SLP shortlist: up to half from 1B and half from 2B so neither starves the other!
        cands_1b.sort_unstable_by(|a, b| {
            let a_ok = a.squares.len() >= n;
            let b_ok = b.squares.len() >= n;
            b_ok.cmp(&a_ok)
                .then_with(|| a.l_box.partial_cmp(&b.l_box).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| b.squares.len().cmp(&a.squares.len()))
        });
        cands_2b.sort_unstable_by(|a, b| {
            let a_ok = a.squares.len() >= n;
            let b_ok = b.squares.len() >= n;
            b_ok.cmp(&a_ok)
                .then_with(|| a.l_box.partial_cmp(&b.l_box).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| b.squares.len().cmp(&a.squares.len()))
        });
        let hits_ge_n = cands_1b.iter().filter(|c| c.squares.len() >= n).count()
            + cands_2b.iter().filter(|c| c.squares.len() >= n).count();

        if let Some(smlt_path) = export_smlt {
            if target_ns.len() == 1 {
                let cnt = export_smlt_file(smlt_path, n, &cands_1b, &cands_2b, 64)?;
                println!(
                    "[forge] exported {} de-novo seeds (n={}) to {} (1B_avail={} 2B_avail={})",
                    cnt,
                    n,
                    smlt_path.display(),
                    cands_1b.len(),
                    cands_2b.len()
                );
            }
        }

        let half_slp = (max_slp / 2).max(8);
        let mut slp_list: Vec<&ForgeCandidate> = Vec::with_capacity(max_slp);
        slp_list.extend(cands_1b.iter().filter(|c| c.squares.len() + 1 >= n).take(half_slp));
        slp_list.extend(cands_2b.iter().filter(|c| c.squares.len() + 1 >= n).take(max_slp.saturating_sub(slp_list.len())));
        if slp_list.len() < max_slp {
            let used_1b = cands_1b.iter().filter(|c| c.squares.len() + 1 >= n).take(half_slp).count();
            slp_list.extend(
                cands_1b
                    .iter()
                    .filter(|c| c.squares.len() + 1 >= n)
                    .skip(used_1b)
                    .take(max_slp - slp_list.len()),
            );
        }

        let out_mtx = Mutex::new(());
        let slp_results: Vec<(f64, bool, String, Option<Packing>)> = pool.install(|| {
            slp_list
                .par_iter()
                .map_init(
                    || (HighsCtx::new(), Lbfgs::new(12)),
                    |(slp_ctx, lbfgs), cand| {
                        match gentle_untangle_and_compact(slp_ctx, lbfgs, cand, n, cur_l, clearance) {
                            Some((p, fl, is_win)) => {
                                if is_win {
                                    let _g = out_mtx.lock().unwrap();
                                    let rec = p.to_candidate_record_verbatim(&format!("forge_{}", cand.tag));
                                    let _ = append_candidate_jsonl(out_jsonl, &rec);
                                }
                                (fl, is_win, cand.tag.clone(), Some(p))
                            }
                            None => (f64::INFINITY, false, cand.tag.clone(), None),
                        }
                    },
                )
                .collect()
        });

        let mut slp_ok = 0usize;
        let mut wins = 0usize;
        let mut best_slp_l = f64::INFINITY;
        let mut best_tag = String::new();
        for (fl, is_win, tag, p_opt) in slp_results {
            if p_opt.is_some() {
                slp_ok += 1;
                if is_win {
                    wins += 1;
                }
                if fl < best_slp_l {
                    best_slp_l = fl;
                    best_tag = tag;
                }
            }
        }
        let delta_str = if best_slp_l.is_finite() {
            format!("{:+.6}", best_slp_l - cur_l)
        } else {
            "n/a".to_string()
        };
        let best_l_str = if best_slp_l.is_finite() {
            format!("{:.6}", best_slp_l)
        } else {
            "n/a".to_string()
        };
        println!(
            "[forge] n={:4} cur={:.6} pub={:.6} | 1B_best={:4} 2B_best={:4} | hits>=n={:3} slp_ok={:2} wins={} best_L={} (delta={}) [{}] | {:.1}s",
            n,
            cur_l,
            pub_l,
            best_1b,
            best_2b,
            hits_ge_n,
            slp_ok,
            wins,
            best_l_str,
            delta_str,
            best_tag,
            t_n.elapsed().as_secs_f64()
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_forge_lane_exact_zero_overlap() {
        let l_box = 15.65;
        let grid = LaneGrid::new(l_box, -26.0, 0.25, 0.0, false, None);
        let empty: Vec<Vec<(f64, f64)>> = vec![Vec::new(); grid.num_lanes()];
        let sq = grid.extract_squares(&empty);
        assert!(sq.len() >= 150, "expected dense lanes, got {}", sq.len());
        let ov = max_overlap(&sq, 0.0);
        assert!(ov <= 1e-12, "exact tol=0 lane overlap should be ~0, got {}", ov);
        let (min_x, min_y, max_x, max_y) = bounding_box(&sq);
        assert!(min_x >= -1e-9 && min_y >= -1e-9, "out of lower bounds: {}, {}", min_x, min_y);
        assert!(max_x <= l_box + 1e-9 && max_y <= l_box + 1e-9, "out of upper bounds: {}, {}", max_x, max_y);
    }

    #[test]
    fn test_forge_1b_and_2b_smoke() {
        let t0 = Instant::now();
        // 1B smoke on n=229
        let l_229 = 15.6447;
        let (bu, bt, bcl, bcr, bsl, bsr) =
            forge_1band_sa(l_229, -26.5, 0.0, 2, 13, 1, false, 0.015, 24, 25_000, 42);
        let u = make_upright_squares(15, l_229 - 15.0, &bcl, &bcr, bsl, bsr, false);
        assert!(max_overlap(&u, 0.0) <= 1e-12, "1B upright must have zero internal overlap");
        assert!(bu + bt >= 210, "1B smoke count too low: {}+{}", bu, bt);

        // 2B smoke on n=585
        let mut mip_ctx = HighsMipCtx::new(1.0);
        let l_585 = 24.6881;
        let (bt2, cand2) = forge_2band_sa_and_refine(
            &mut mip_ctx,
            l_585,
            TwoBandMode::OppCor,
            23.0,
            0.0,
            -23.0,
            0.5,
            0.0,
            0.015,
            15_000,
            7,
        );
        assert!(bt2 >= 500, "2B smoke SA count too low: {}", bt2);
        assert!(cand2.squares.len() >= 480, "2B refined count too low: {}", cand2.squares.len());
        let ov2 = max_overlap(&cand2.squares, 0.0);
        assert!(ov2 <= 0.025, "2B resolved overlap should be bounded by iface_tol, got {}", ov2);
        assert!(t0.elapsed().as_secs_f64() < 15.0, "smoke test too slow: {:?}", t0.elapsed());
    }
}
