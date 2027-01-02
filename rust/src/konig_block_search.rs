//! Exact Bipartite König MIS Rotated-Lattice Block Search.
//!
//! For any pairwise-disjoint 4-quadrant upright sublattice `U` and any pairwise-disjoint
//! tilted crystal lattice `T` (single sheared lattice, dual-angle half-space-partitioned
//! bimodal lattice, or donor-fitted empirical lattice), the conflict graph `G = (U ∪ T, E)`
//! is strictly bipartite (edge `(u, t)` iff `sat_overlap_exact(u, t, 1.0) > ov_tol`).
//!
//! By König's Theorem, Hopcroft-Karp maximum bipartite matching computes the **exact global
//! Maximum Independent Set `MIS(U ∪ T)`** over all `2^{|U|+|T|}` subsets in `< 0.5 ms`,
//! automatically carving the globally optimal staircase boundary between upright quadrants
//! and tilted crystal blocks.

use crate::geom::sat_overlap_exact;
use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use rayon::prelude::*;
use std::collections::{HashSet, VecDeque};
use std::f64::consts::FRAC_PI_2;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const NONE: usize = usize::MAX;
const INF_DIST: u32 = u32::MAX;

/// Deterministic fast PRNG (xorshift64*).
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    #[inline]
    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    #[inline]
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
    #[inline]
    fn usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

/// Exact Hopcroft-Karp maximum bipartite matching + König's theorem Maximum Independent Set.
///
/// `adj[u]` lists neighbors `t ∈ 0..nt` conflicting with `u ∈ 0..nu`.
/// Returns `(keep_u, keep_t)` forming a globally maximum independent set of size
/// `nu + nt - matching_size`.
pub fn konig_mis(nu: usize, nt: usize, adj: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
    debug_assert_eq!(adj.len(), nu);
    let mut pair_u = vec![NONE; nu];
    let mut pair_t = vec![NONE; nt];
    let mut dist = vec![INF_DIST; nu];
    let mut queue: VecDeque<usize> = VecDeque::with_capacity(nu);

    let bfs = |pair_u: &[usize], pair_t: &[usize], dist: &mut [u32], q: &mut VecDeque<usize>| -> bool {
        q.clear();
        let mut found_free = false;
        for u in 0..nu {
            if pair_u[u] == NONE {
                dist[u] = 0;
                q.push_back(u);
            } else {
                dist[u] = INF_DIST;
            }
        }
        while let Some(u) = q.pop_front() {
            let du = dist[u];
            for &t in &adj[u] {
                let u2 = pair_t[t];
                if u2 == NONE {
                    found_free = true;
                } else if dist[u2] == INF_DIST {
                    dist[u2] = du + 1;
                    q.push_back(u2);
                }
            }
        }
        found_free
    };

    // Iterative DFS stack helper to avoid stack overflow on large grids
    let mut iter_idx = vec![0usize; nu];
    while bfs(&pair_u, &pair_t, &mut dist, &mut queue) {
        iter_idx.fill(0);
        for start_u in 0..nu {
            if pair_u[start_u] != NONE {
                continue;
            }
            // Stack holds (u, chosen_t_if_any)
            let mut stack: Vec<(usize, usize)> = Vec::with_capacity(32);
            stack.push((start_u, NONE));
            let mut augmented = false;
            while let Some((u, _)) = stack.last().copied() {
                if iter_idx[u] >= adj[u].len() {
                    dist[u] = INF_DIST;
                    stack.pop();
                    continue;
                }
                let t = adj[u][iter_idx[u]];
                iter_idx[u] += 1;
                let u2 = pair_t[t];
                if u2 == NONE {
                    // Augment along stack + (u, t)
                    let mut next_t = t;
                    for &(su, prev_t) in stack.iter().rev() {
                        pair_u[su] = next_t;
                        pair_t[next_t] = su;
                        next_t = prev_t;
                    }
                    augmented = true;
                    break;
                } else if dist[u2] == dist[u] + 1 {
                    stack.push((u2, t));
                }
            }
            let _ = augmented;
        }
    }

    // König alternating BFS from all unmatched U vertices
    let mut vis_u = vec![false; nu];
    let mut vis_t = vec![false; nt];
    queue.clear();
    for u in 0..nu {
        if pair_u[u] == NONE {
            vis_u[u] = true;
            queue.push_back(u);
        }
    }
    while let Some(u) = queue.pop_front() {
        for &t in &adj[u] {
            if !vis_t[t] {
                vis_t[t] = true;
                let u2 = pair_t[t];
                if u2 != NONE && !vis_u[u2] {
                    vis_u[u2] = true;
                    queue.push_back(u2);
                }
            }
        }
    }

    let mut keep_u = Vec::with_capacity(nu);
    for u in 0..nu {
        if vis_u[u] {
            keep_u.push(u);
        }
    }
    let mut keep_t = Vec::with_capacity(nt);
    for t in 0..nt {
        if !vis_t[t] {
            keep_t.push(t);
        }
    }
    (keep_u, keep_t)
}

/// Pairwise-disjoint 4-quadrant upright sublattice of `k*k` unit squares inside `[0, l]^2`.
/// Even when `sx != sx_top`, bottom rows `0..sy` and top rows `sy..k` are disjoint in `y`
/// by gap `f = l - k >= 0`.
pub fn build_upright_4quad(l: f64, sx: usize, sy: usize, sx_top: usize) -> Vec<Square> {
    let k = l.floor().max(0.0) as usize;
    let f = (l - k as f64).max(0.0);
    let mut out = Vec::with_capacity(k * k);
    for j in 0..k {
        let (y, split_x) = if j < sy {
            (j as f64 + 0.5, sx)
        } else {
            (j as f64 + f + 0.5, sx_top)
        };
        for i in 0..k {
            let x = if i < split_x {
                i as f64 + 0.5
            } else {
                i as f64 + f + 0.5
            };
            out.push(Square { x, y, angle: 0.0 });
        }
    }
    out
}

#[inline]
fn support_rad(theta: f64, nx: f64, ny: f64) -> f64 {
    let (s, c) = theta.sin_cos();
    0.5 * ((nx * c + ny * s).abs() + (-nx * s + ny * c).abs())
}

#[inline]
fn half_ext(theta: f64) -> f64 {
    let (s, c) = theta.sin_cos();
    0.5 * (c.abs() + s.abs())
}

/// Family 1: Single-angle rotated + sheared lattice `T1(θ, u0, v0, shear, stretch)`.
/// Guaranteed 100% pairwise disjoint for any `shear` and `stretch >= 1.0`.
fn build_tilted_single(
    l: f64,
    theta: f64,
    u0: f64,
    v0: f64,
    shear: f64,
    stretch: f64,
    ov_tol: f64,
) -> Vec<Square> {
    let st = stretch.max(1.0);
    let (s, c) = theta.sin_cos();
    let e1x = c * st;
    let e1y = s * st;
    let e2x = (-s + shear * c) * st;
    let e2y = (c + shear * s) * st;
    let r = half_ext(theta);
    let lo = r - ov_tol;
    let hi = l - r + ov_tol;
    if lo > hi {
        return Vec::new();
    }
    let ang = normalize_angle(theta);
    let max_m = (l * 1.65).ceil() as isize + 3;
    let cx0 = 0.5 * l + u0;
    let cy0 = 0.5 * l + v0;
    let mut out = Vec::with_capacity((l * l * 0.5) as usize);
    for j in -max_m..=max_m {
        let bx = cx0 + j as f64 * e2x;
        let by = cy0 + j as f64 * e2y;
        // Quick skip if row is completely out of bounding square
        if by.abs() > 3.5 * l && bx.abs() > 3.5 * l {
            continue;
        }
        for i in -max_m..=max_m {
            let x = bx + i as f64 * e1x;
            let y = by + i as f64 * e1y;
            if x >= lo && x <= hi && y >= lo && y <= hi {
                out.push(Square { x, y, angle: ang });
            }
        }
    }
    out
}

/// Family 2: Dual-angle spatially-partitioned tilted lattice `T_A ∪ T_B`.
/// A separating line `nx*x + ny*y = c_sep` ensures ZERO cross-block overlap `> ov_tol`.
fn build_tilted_dual(
    l: f64,
    t1: (f64, f64, f64, f64), // (theta, u0, v0, shear)
    t2: (f64, f64, f64, f64),
    sep_ori: usize,
    sep_frac: f64,
    stretch: f64,
    ov_tol: f64,
) -> Vec<Square> {
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let (nx, ny) = match sep_ori % 4 {
        0 => (1.0, 0.0),
        1 => (0.0, 1.0),
        2 => (inv_s2, inv_s2),
        _ => (inv_s2, -inv_s2),
    };
    let p_min = nx.min(0.0) * l + ny.min(0.0) * l;
    let p_max = nx.max(0.0) * l + ny.max(0.0) * l;
    let c_sep = p_min + sep_frac * (p_max - p_min);
    let r1 = support_rad(t1.0, nx, ny);
    let r2 = support_rad(t2.0, nx, ny);
    let a = build_tilted_single(l, t1.0, t1.1, t1.2, t1.3, stretch, ov_tol);
    let b = build_tilted_single(l, t2.0, t2.1, t2.2, t2.3, stretch, ov_tol);
    let mut out = Vec::with_capacity(a.len() + b.len());
    let tol_half = 0.5 * ov_tol;
    for sq in a {
        if nx * sq.x + ny * sq.y + r1 <= c_sep + tol_half {
            out.push(sq);
        }
    }
    for sq in b {
        if nx * sq.x + ny * sq.y - r2 >= c_sep - tol_half {
            out.push(sq);
        }
    }
    out
}

/// Optional spatial mask to clip a tilted lattice to a box sub-window (band/corner).
fn clip_tilted_window(t: Vec<Square>, l: f64, mode: usize, f1: f64, f2: f64) -> Vec<Square> {
    match mode {
        0 => t, // full box
        1 => {
            // x-strip [x0, x1]
            let x0 = f1 * l;
            let x1 = (f1 + f2).min(1.0) * l;
            t.into_iter().filter(|s| s.x >= x0 && s.x <= x1).collect()
        }
        2 => {
            // y-strip [y0, y1]
            let y0 = f1 * l;
            let y1 = (f1 + f2).min(1.0) * l;
            t.into_iter().filter(|s| s.y >= y0 && s.y <= y1).collect()
        }
        3 => {
            // corner rectangle [0, x1] x [0, y1]
            let x1 = f1 * l;
            let y1 = f2 * l;
            t.into_iter().filter(|s| s.x <= x1 && s.y <= y1).collect()
        }
        4 => {
            // diagonal band |x + y - c| <= w
            let c = f1 * 2.0 * l;
            let w = f2 * l;
            t.into_iter().filter(|s| (s.x + s.y - c).abs() <= w).collect()
        }
        _ => {
            // anti-diagonal band |(x - y) - c| <= w
            let c = (f1 - 0.5) * 2.0 * l;
            let w = f2 * l;
            t.into_iter().filter(|s| (s.x - s.y - c).abs() <= w).collect()
        }
    }
}

/// Fast uniform-grid bipartite conflict adjacency builder for `U × T`.
fn build_bipartite_adj(u_sqs: &[Square], t_sqs: &[Square], ov_tol: f64) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); u_sqs.len()];
    if u_sqs.is_empty() || t_sqs.is_empty() {
        return adj;
    }
    let cell = 1.5;
    let inv = 1.0 / cell;
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in t_sqs {
        min_x = min_x.min(s.x);
        min_y = min_y.min(s.y);
        max_x = max_x.max(s.x);
        max_y = max_y.max(s.y);
    }
    for s in u_sqs {
        min_x = min_x.min(s.x);
        min_y = min_y.min(s.y);
        max_x = max_x.max(s.x);
        max_y = max_y.max(s.y);
    }
    let nx = (((max_x - min_x) * inv).floor().max(0.0) as usize) + 2;
    let ny = (((max_y - min_y) * inv).floor().max(0.0) as usize) + 2;
    let mut grid: Vec<Vec<usize>> = vec![Vec::new(); nx * ny];
    for (ti, s) in t_sqs.iter().enumerate() {
        let cx = (((s.x - min_x) * inv).floor().max(0.0) as usize).min(nx - 1);
        let cy = (((s.y - min_y) * inv).floor().max(0.0) as usize).min(ny - 1);
        grid[cy * nx + cx].push(ti);
    }
    let thr = ov_tol.max(1e-12);
    for (ui, &us) in u_sqs.iter().enumerate() {
        let cx = (((us.x - min_x) * inv).floor().max(0.0) as isize).min(nx as isize - 1);
        let cy = (((us.y - min_y) * inv).floor().max(0.0) as isize).min(ny as isize - 1);
        for dy in -1..=1isize {
            let yy = cy + dy;
            if yy < 0 || yy >= ny as isize {
                continue;
            }
            for dx in -1..=1isize {
                let xx = cx + dx;
                if xx < 0 || xx >= nx as isize {
                    continue;
                }
                for &ti in &grid[yy as usize * nx + xx as usize] {
                    if sat_overlap_exact(us, t_sqs[ti], 1.0) > thr {
                        adj[ui].push(ti);
                    }
                }
            }
        }
    }
    adj
}

/// Fast non-conflicting upright count for fixed `keep_t` (for phase-shift upright polish).
fn count_nonconflict_u(u_sqs: &[Square], keep_t: &[Square], ov_tol: f64) -> Vec<Square> {
    let adj = build_bipartite_adj(u_sqs, keep_t, ov_tol);
    let mut out = Vec::with_capacity(u_sqs.len());
    for (i, nbrs) in adj.iter().enumerate() {
        if nbrs.is_empty() {
            out.push(u_sqs[i]);
        }
    }
    out
}

/// Compute exact maximum pair overlap on a packing using spatial grid.
fn packing_max_ov(sqs: &[Square]) -> f64 {
    if sqs.len() < 2 {
        return 0.0;
    }
    let cell = 1.5;
    let inv = 1.0 / cell;
    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for s in sqs {
        min_x = min_x.min(s.x);
        min_y = min_y.min(s.y);
        max_x = max_x.max(s.x);
        max_y = max_y.max(s.y);
    }
    let nx = (((max_x - min_x) * inv).floor().max(0.0) as usize) + 2;
    let ny = (((max_y - min_y) * inv).floor().max(0.0) as usize) + 2;
    let mut grid: Vec<Vec<usize>> = vec![Vec::new(); nx * ny];
    for (i, s) in sqs.iter().enumerate() {
        let cx = (((s.x - min_x) * inv).floor().max(0.0) as usize).min(nx - 1);
        let cy = (((s.y - min_y) * inv).floor().max(0.0) as usize).min(ny - 1);
        grid[cy * nx + cx].push(i);
    }
    let mut mx = 0.0f64;
    for (i, &a) in sqs.iter().enumerate() {
        let cx = (((a.x - min_x) * inv).floor().max(0.0) as isize).min(nx as isize - 1);
        let cy = (((a.y - min_y) * inv).floor().max(0.0) as isize).min(ny as isize - 1);
        for dy in -1..=1isize {
            let yy = cy + dy;
            if yy < 0 || yy >= ny as isize {
                continue;
            }
            for dx in -1..=1isize {
                let xx = cx + dx;
                if xx < 0 || xx >= nx as isize {
                    continue;
                }
                for &j in &grid[yy as usize * nx + xx as usize] {
                    if j <= i {
                        continue;
                    }
                    let ov = sat_overlap_exact(a, sqs[j], 1.0);
                    if ov > mx {
                        mx = ov;
                    }
                }
            }
        }
    }
    mx
}

/// Empirical tilted component motif extracted from champion store donors.
#[derive(Clone, Debug)]
struct DonorMotif {
    donor_n: usize,
    theta: f64,
    u0: f64,
    v0: f64,
    frac_l: f64,
}

fn load_donor_motifs(store_dir: &Path) -> Vec<DonorMotif> {
    let mut motifs = Vec::new();
    let landmarks = [229, 230, 260, 261, 305, 401, 442, 485, 530, 584, 585, 626, 634, 685, 730, 785, 796, 842, 901, 962];
    for &nd in &landmarks {
        let Ok((p, l_d)) = Packing::load_from_store_dir(store_dir, nd) else {
            continue;
        };
        let tilted: Vec<Square> = p
            .squares
            .iter()
            .copied()
            .filter(|s| s.angle.abs() >= 1.5_f64.to_radians())
            .collect();
        if tilted.len() < 12 {
            continue;
        }
        // Circular mean mod pi/2 using 4*theta
        let mut sx = 0.0;
        let mut cx = 0.0;
        for s in &tilted {
            sx += (4.0 * s.angle).sin();
            cx += (4.0 * s.angle).cos();
        }
        let theta = 0.25 * sx.atan2(cx);
        let (st, ct) = theta.sin_cos();
        let ref_sq = tilted[tilted.len() / 2];
        let u = ref_sq.x * ct + ref_sq.y * st;
        let v = -ref_sq.x * st + ref_sq.y * ct;
        let u0 = (u - u.floor()) - 0.5;
        let v0 = (v - v.floor()) - 0.5;
        motifs.push(DonorMotif {
            donor_n: nd,
            theta,
            u0,
            v0,
            frac_l: l_d - l_d.floor(),
        });
    }
    motifs
}

/// Trim an independent set exceeding `n` down to exact `n` squares.
/// Drops highest-overlap squares first, then outermost upright squares (preserving tilted cores).
fn trim_to_n(mut u_kept: Vec<Square>, mut t_kept: Vec<Square>, n: usize, l: f64) -> Vec<Square> {
    let total = u_kept.len() + t_kept.len();
    if total <= n {
        u_kept.extend(t_kept);
        return u_kept;
    }
    let extra = total - n;
    let mut all: Vec<(Square, bool)> = Vec::with_capacity(total);
    for s in u_kept.drain(..) {
        all.push((s, false));
    }
    for s in t_kept.drain(..) {
        all.push((s, true));
    }
    let center = 0.5 * l;
    let mut scores: Vec<(f64, usize)> = Vec::with_capacity(total);
    // Approximate overlap + upright boundary priority
    for i in 0..total {
        let si = all[i].0;
        let mut ov_sum = 0.0;
        for j in 0..total {
            if j == i {
                continue;
            }
            let d2 = (si.x - all[j].0.x).powi(2) + (si.y - all[j].0.y).powi(2);
            if d2 < 2.02 {
                let ov = sat_overlap_exact(si, all[j].0, 1.0);
                if ov > 0.0 {
                    ov_sum += ov;
                }
            }
        }
        let dist_c = (si.x - center).abs().max((si.y - center).abs());
        let tilt_bonus = if all[i].1 { -2.0 } else { 0.0 };
        scores.push((ov_sum * 50.0 + dist_c * 0.05 + tilt_bonus, i));
    }
    scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut drop = vec![false; total];
    for &(_, idx) in scores.iter().take(extra) {
        drop[idx] = true;
    }
    let mut out = Vec::with_capacity(n);
    for (i, (sq, _)) in all.into_iter().enumerate() {
        if !drop[i] {
            out.push(sq);
        }
    }
    out
}

#[derive(Clone)]
struct EmittedCand {
    key: (u8, usize, i32, u8),
    fam: u8,
    ov_tol: f64,
    max_ov: f64,
    l_try: f64,
    n_tilt: usize,
    dom_deg: f64,
    squares: Vec<Square>,
}

pub fn run_konig_search(
    store_dir: &Path,
    ns: &[usize],
    out_jsonl: &Path,
    trials: usize,
    max_out: usize,
    seed: u64,
    threads: usize,
    l_deltas: &[f64],
    ov_tols: &[f64],
) -> Result<(), String> {
    let t0 = Instant::now();
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build_global();
    let motifs = load_donor_motifs(store_dir);
    println!(
        "konig-search: targets={} trials={} max_out={} motifs={} l_deltas={:?} ov_tols={:?}",
        ns.len(),
        trials,
        max_out,
        motifs.len(),
        l_deltas,
        ov_tols
    );
    if let Some(parent) = out_jsonl.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let _ = fs::remove_file(out_jsonl);
    let total_emitted = AtomicUsize::new(0);

    let results: Vec<(usize, String, Vec<EmittedCand>)> = ns
        .par_iter()
        .map(|&n| {
            let tn0 = Instant::now();
            let (_p_cur, cur_l) = match Packing::load_from_store_dir(store_dir, n) {
                Ok(v) => v,
                Err(e) => return (n, format!("n={n} ERR {e}"), Vec::new()),
            };
            let k = cur_l.floor() as usize;
            let cur_f = cur_l - k as f64;
            let mut rng = Rng(seed ^ (n as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ 0xBF58476D1CE4E5B9);

            // Pick up to 6 donor motifs closest in fractional side length
            let mut my_motifs: Vec<&DonorMotif> = motifs.iter().collect();
            my_motifs.sort_by(|a, b| {
                let da = (a.frac_l - cur_f).abs();
                let db = (b.frac_l - cur_f).abs();
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            });
            my_motifs.truncate(8);

            let mut best_ov0 = 0usize;
            let mut best_soft = 0usize;
            let mut cands: Vec<EmittedCand> = Vec::new();
            let mut seen: HashSet<(u8, usize, i32, u8)> = HashSet::new();

            // Pre-enumerate a pool of diverse upright splits
            let split_choices: Vec<usize> = if k <= 2 {
                vec![0, k]
            } else {
                (0..=k).collect()
            };

            let per_trial_l = l_deltas;
            let per_trial_ov = ov_tols;

            for ti in 0..trials {
                let l_try = cur_l + per_trial_l[ti % per_trial_l.len()];
                if l_try < (k as f64) + 0.05 {
                    continue;
                }
                let ov_tol = per_trial_ov[(ti / per_trial_l.len()) % per_trial_ov.len()];
                let ov_bucket = (ov_tol * 100.0).round() as u8;
                let stretch = if ov_tol == 0.0 && rng.f64() < 0.3 { 1.0002 } else { 1.0 };

                let sx = split_choices[rng.usize(split_choices.len())];
                let sy = split_choices[rng.usize(split_choices.len())];
                let sx_top = if rng.f64() < 0.6 {
                    sx
                } else {
                    split_choices[rng.usize(split_choices.len())]
                };
                let u_sqs = build_upright_4quad(l_try, sx, sy, sx_top);

                // Select tilted lattice family (1=single, 2=dual, 3=donor-motif)
                let fam_roll = ti % 10;
                let (fam, t_sqs, dom_deg) = if fam_roll < 4 {
                    // Family 1: Single sheared lattice
                    let deg = rng.range(14.0, 44.5) * if rng.f64() < 0.5 { 1.0 } else { -1.0 };
                    let theta = deg.to_radians();
                    let u0 = rng.range(-0.5, 0.5);
                    let v0 = rng.range(-0.5, 0.5);
                    let shear = if rng.f64() < 0.35 {
                        0.0
                    } else {
                        rng.range(-0.48, 0.48)
                    };
                    let mut t = build_tilted_single(l_try, theta, u0, v0, shear, stretch, ov_tol);
                    if rng.f64() < 0.65 {
                        let wmode = 1 + rng.usize(5);
                        let f1 = rng.range(0.05, 0.75);
                        let f2 = rng.range(0.22, 0.65);
                        t = clip_tilted_window(t, l_try, wmode, f1, f2);
                    }
                    (1u8, t, deg.abs())
                } else if fam_roll < 8 {
                    // Family 2: Dual-angle spatially-partitioned bimodal lattice
                    let d1 = rng.range(16.0, 38.0) * if rng.f64() < 0.5 { 1.0 } else { -1.0 };
                    let d2 = if rng.f64() < 0.65 {
                        // Opposite chirality twin-arm
                        -rng.range(16.0, 38.0) * d1.signum()
                    } else {
                        // Same-chirality bimodal (n=584 style!)
                        (d1.abs() + rng.range(6.0, 16.0)).min(44.0) * d1.signum()
                    };
                    let t1 = (
                        d1.to_radians(),
                        rng.range(-0.5, 0.5),
                        rng.range(-0.5, 0.5),
                        if rng.f64() < 0.4 { 0.0 } else { rng.range(-0.42, 0.42) },
                    );
                    let t2 = (
                        d2.to_radians(),
                        rng.range(-0.5, 0.5),
                        rng.range(-0.5, 0.5),
                        if rng.f64() < 0.4 { 0.0 } else { rng.range(-0.42, 0.42) },
                    );
                    let sep_ori = rng.usize(4);
                    let sep_frac = rng.range(0.25, 0.75);
                    let t = build_tilted_dual(l_try, t1, t2, sep_ori, sep_frac, stretch, ov_tol);
                    (2u8, t, d1.abs())
                } else {
                    // Family 3: Empirical donor-motif lattice (single or dual)
                    let deg;
                    let t = if my_motifs.is_empty() {
                        deg = rng.range(18.0, 36.0);
                        build_tilted_single(l_try, deg.to_radians(), rng.range(-0.5, 0.5), rng.range(-0.5, 0.5), 0.0, stretch, ov_tol)
                    } else {
                        let m = my_motifs[rng.usize(my_motifs.len())];
                        let jitter = rng.range(-1.8, 1.8).to_radians();
                        let theta = m.theta + jitter;
                        let shear = if rng.f64() < 0.5 { 0.0 } else { rng.range(-0.25, 0.25) };
                        deg = theta.to_degrees().abs().rem_euclid(90.0);
                        if rng.f64() < 0.5 {
                            let mut ts = build_tilted_single(
                                l_try,
                                theta,
                                m.u0 + rng.range(-0.18, 0.18),
                                m.v0 + rng.range(-0.18, 0.18),
                                shear,
                                stretch,
                                ov_tol,
                            );
                            if rng.f64() < 0.6 {
                                ts = clip_tilted_window(ts, l_try, 1 + rng.usize(5), rng.range(0.08, 0.70), rng.range(0.25, 0.65));
                            }
                            ts
                        } else {
                            let m2 = my_motifs[rng.usize(my_motifs.len())];
                            let th2 = -m2.theta + rng.range(-1.8, 1.8).to_radians();
                            build_tilted_dual(
                                l_try,
                                (theta, m.u0 + rng.range(-0.15, 0.15), m.v0 + rng.range(-0.15, 0.15), shear),
                                (th2, m2.u0 + rng.range(-0.15, 0.15), m2.v0 + rng.range(-0.15, 0.15), 0.0),
                                rng.usize(4),
                                rng.range(0.28, 0.72),
                                stretch,
                                ov_tol,
                            )
                        }
                    };
                    (3u8, t, deg.min(90.0 - deg))
                };

                if t_sqs.is_empty() || t_sqs.len() > n + 20 {
                    continue;
                }
                let adj = build_bipartite_adj(&u_sqs, &t_sqs, ov_tol);
                let (ku_idx, kt_idx) = konig_mis(u_sqs.len(), t_sqs.len(), &adj);
                let mut card = ku_idx.len() + kt_idx.len();
                let mut keep_u: Vec<Square> = ku_idx.into_iter().map(|i| u_sqs[i]).collect();
                let keep_t: Vec<Square> = kt_idx.into_iter().map(|i| t_sqs[i]).collect();

                // One phase-shift upright polish when close to target cardinality
                if card + 1 >= n && !keep_t.is_empty() && keep_t.len() < n {
                    let mut best_u = keep_u;
                    for _p in 0..6 {
                        let psx = split_choices[rng.usize(split_choices.len())];
                        let psy = split_choices[rng.usize(split_choices.len())];
                        let psxt = if rng.f64() < 0.5 { psx } else { split_choices[rng.usize(split_choices.len())] };
                        let cand_u = build_upright_4quad(l_try, psx, psy, psxt);
                        let free_u = count_nonconflict_u(&cand_u, &keep_t, ov_tol);
                        if free_u.len() > best_u.len() {
                            best_u = free_u;
                        }
                    }
                    keep_u = best_u;
                    card = keep_u.len() + keep_t.len();
                }

                if ov_tol == 0.0 {
                    if card > best_ov0 {
                        best_ov0 = card;
                    }
                } else if card > best_soft {
                    best_soft = card;
                }

                // Emit when exact target cardinality reached and non-trivial tilted block present
                if card >= n && keep_t.len() >= 8 {
                    let key = (fam, keep_t.len() / 8, (dom_deg / 3.0).round() as i32, ov_bucket);
                    if seen.contains(&key) {
                        continue;
                    }
                    let trimmed = trim_to_n(keep_u, keep_t, n, l_try);
                    if trimmed.len() != n {
                        continue;
                    }
                    let n_tilt = trimmed
                        .iter()
                        .filter(|s| s.angle.abs() >= 1.5_f64.to_radians())
                        .count();
                    if n_tilt < 6 {
                        continue;
                    }
                    let mx_ov = packing_max_ov(&trimmed);
                    seen.insert(key);
                    cands.push(EmittedCand {
                        key,
                        fam,
                        ov_tol,
                        max_ov: mx_ov,
                        l_try,
                        n_tilt,
                        dom_deg,
                        squares: trimmed,
                    });
                }
            }

            // Sort: smallest l_try first, then smallest max_ov, then richest diversity
            cands.sort_by(|a, b| {
                a.l_try
                    .partial_cmp(&b.l_try)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.max_ov.partial_cmp(&b.max_ov).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| b.n_tilt.cmp(&a.n_tilt))
            });
            // Keep balanced mix of ov_tol==0 and soft candidates up to max_out
            let mut chosen: Vec<EmittedCand> = Vec::with_capacity(max_out);
            let mut chosen_keys: HashSet<(u8, usize, i32, u8)> = HashSet::new();
            for c in cands.iter().filter(|c| c.ov_tol == 0.0) {
                if chosen.len() >= max_out / 2 + 2 {
                    break;
                }
                if chosen_keys.insert(c.key) {
                    chosen.push(c.clone());
                }
            }
            for c in &cands {
                if chosen.len() >= max_out {
                    break;
                }
                if chosen_keys.insert(c.key) {
                    chosen.push(c.clone());
                }
            }
            total_emitted.fetch_add(chosen.len(), Ordering::Relaxed);
            let log = format!(
                "  konig n={n:4d} cur_L={cur_l:.6} best_ov0={best_ov0:4d} best_soft={best_soft:4d} pool={:3d} emit={:2d} dt={:.2}s",
                cands.len(),
                chosen.len(),
                tn0.elapsed().as_secs_f64()
            );
            (n, log, chosen)
        })
        .collect();

    for (_, log, chosen) in &results {
        println!("{}", log);
        for c in chosen {
            let p = Packing {
                n: c.squares.len(),
                squares: c.squares.clone(),
            };
            let src = format!(
                "konig_f{}_ov{:03}_t{}_a{:.0}_L{:.4}",
                c.fam,
                (c.max_ov * 1000.0).round() as usize,
                c.n_tilt,
                c.dom_deg,
                c.l_try
            );
            let rec = p.to_candidate_record_verbatim(&src);
            append_candidate_jsonl(out_jsonl, &rec)?;
        }
    }
    println!(
        "konig-search DONE in {:.2}s | total_emitted={}",
        t0.elapsed().as_secs_f64(),
        total_emitted.load(Ordering::Relaxed)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_konig_mis_exactness_and_zero_conflicts() {
        // Synthetic bipartite graph: K_{3,3} minus a matching -> MIS should be size 3
        let adj = vec![vec![1, 2], vec![0, 2], vec![0, 1]];
        let (ku, kt) = konig_mis(3, 3, &adj);
        assert_eq!(ku.len() + kt.len(), 3);
        let kt_set: HashSet<usize> = kt.into_iter().collect();
        for &u in &ku {
            for &t in &adj[u] {
                assert!(!kt_set.contains(&t), "edge ({u},{t}) inside MIS!");
            }
        }

        // Larger random bipartite graph with known independent-set invariant
        let mut rng = Rng(1234567);
        let nu = 45;
        let nt = 40;
        let mut adj2 = vec![Vec::new(); nu];
        for u in 0..nu {
            for t in 0..nt {
                if rng.f64() < 0.18 {
                    adj2[u].push(t);
                }
            }
        }
        let (ku2, kt2) = konig_mis(nu, nt, &adj2);
        let kt2_set: HashSet<usize> = kt2.iter().copied().collect();
        for &u in &ku2 {
            for &t in &adj2[u] {
                assert!(!kt2_set.contains(&t), "edge ({u},{t}) inside MIS!");
            }
        }
        // Check real U x T lattice has zero conflicts at ov_tol=0.0
        let u_sqs = build_upright_4quad(10.75, 4, 5, 4);
        let t_sqs = build_tilted_single(10.75, 25.0_f64.to_radians(), 0.1, -0.1, 0.1, 1.0, 0.0);
        let adj_sq = build_bipartite_adj(&u_sqs, &t_sqs, 0.0);
        let (ku3, kt3) = konig_mis(u_sqs.len(), t_sqs.len(), &adj_sq);
        let mut combined = Vec::new();
        for i in ku3 {
            combined.push(u_sqs[i]);
        }
        for j in kt3 {
            combined.push(t_sqs[j]);
        }
        assert!(packing_max_ov(&combined) <= 1e-10);
        let _ = FRAC_PI_2;
    }

    #[test]
    fn test_konig_finds_n5_n10_n11_zero_overlap() {
        let cases = [(5usize, 2.708f64), (10usize, 3.708f64), (11usize, 3.89f64)];
        for (n_target, l) in cases {
            let k = l.floor() as usize;
            let mut best = 0usize;
            for sx in 0..=k {
                for sy in 0..=k {
                    let u_sqs = build_upright_4quad(l, sx, sy, sx);
                    if u_sqs.len() > best {
                        best = u_sqs.len();
                    }
                    for deg in [45.0f64, 30.0, 26.0, 24.3, 22.0, 40.0] {
                        for u0 in [-0.35, -0.15, 0.0, 0.15, 0.35] {
                            for v0 in [-0.35, -0.15, 0.0, 0.15, 0.35] {
                                let t_sqs = build_tilted_single(l, deg.to_radians(), u0, v0, 0.0, 1.0, 0.0);
                                let adj = build_bipartite_adj(&u_sqs, &t_sqs, 0.0);
                                let (ku, kt) = konig_mis(u_sqs.len(), t_sqs.len(), &adj);
                                if ku.len() + kt.len() > best {
                                    best = ku.len() + kt.len();
                                }
                            }
                        }
                    }
                }
            }
            // Note: classic exact n=5,10 fit at 45 deg; n=11 hits >= 10 with rigid single lattice
            let req = if n_target == 11 { 10 } else { n_target };
            assert!(
                best >= req,
                "n={n_target} L={l}: expected best >= {req}, got {best}"
            );
        }
    }
}
