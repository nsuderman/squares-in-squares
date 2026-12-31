use crate::dd_sat::center_packing;
use crate::geom::sat_overlap_exact;
use crate::hopper::{find_top_voids, run_hopper};
use crate::lbfgs::Lbfgs;
use crate::model::{Packing, Square};
use crate::polish::coarse_untangle;
use crate::slp::{slp_polish, slp_quick_compact};
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Check whether candidate square `s` clears every square in `existing` with `side = 1 + clr`.
#[inline]
fn clears_all(s: Square, existing: &[Square], side: f64) -> bool {
    let max_d2 = (side * std::f64::consts::SQRT_2) * (side * std::f64::consts::SQRT_2) + 1e-9;
    for &e in existing {
        let dx = e.x - s.x;
        let dy = e.y - s.y;
        if dx * dx + dy * dy >= max_d2 {
            continue;
        }
        if sat_overlap_exact(s, e, side) > 0.0 {
            return false;
        }
    }
    true
}

/// Exact-SAT 1D tilted-row slicer: given obstacle squares `obstacles`, box `[0, l_box]^2`,
/// tilt angle `theta`, optional slanted corridor `c_lo <= x + alpha*y <= c_hi`, and phase `v_phase`,
/// packs the exact maximal number of unit-spaced tilted squares on every normal row `v_j`.
pub fn slice_tilted_rows_exact(
    obstacles: &[Square],
    l_box: f64,
    theta: f64,
    corridor: Option<(f64, f64, f64)>, // (alpha, c_lo, c_hi)
    v_phase: f64,
    clr: f64,
) -> Vec<Square> {
    let step = 1.0 + clr;
    let (st, ct) = theta.sin_cos();
    let r_box = 0.5 * (ct.abs() + st.abs()) + 0.5 * clr;
    let diag = l_box * std::f64::consts::SQRT_2 + 2.0;
    let j_max = (diag / step).ceil() as i32;
    let half_l = 0.5 * l_box;
    let u_scan_step = 0.25;

    // Precompute obstacle rotated (uc, vc) for fast v-filtering
    let obs_uv: Vec<(f64, f64, Square)> = obstacles
        .iter()
        .map(|&e| {
            let ex = e.x - half_l;
            let ey = e.y - half_l;
            (ex * ct + ey * st, -ex * st + ey * ct, e)
        })
        .collect();

    let mut out = Vec::new();
    let eps = 1e-4;
    for j in -j_max..=j_max {
        let v = (j as f64 + v_phase) * step;

        // Collect all obstacle squares near row v
        let mut nearby: Vec<(f64, Square)> = Vec::new();
        for &(uc, vc, e) in &obs_uv {
            if (v - vc).abs() < 1.5 + clr {
                nearby.push((uc, e));
            }
        }

        // Exact box interval for u where (x, y) stays in [r_box, l_box - r_box]^2
        let mut u_lo = -diag;
        let mut u_hi = diag;

        // x = u*ct - v*st + half_l in [r_box, l_box - r_box]
        let x_min = r_box - half_l + v * st;
        let x_max = l_box - r_box - half_l + v * st;
        if ct.abs() > 1e-9 {
            let (a, b) = (x_min / ct, x_max / ct);
            u_lo = u_lo.max(a.min(b));
            u_hi = u_hi.min(a.max(b));
        } else if 0.0 < x_min || 0.0 > x_max {
            continue;
        }
        // y = u*st + v*ct + half_l in [r_box, l_box - r_box]
        let y_min = r_box - half_l - v * ct;
        let y_max = l_box - r_box - half_l - v * ct;
        if st.abs() > 1e-9 {
            let (a, b) = (y_min / st, y_max / st);
            u_lo = u_lo.max(a.min(b));
            u_hi = u_hi.min(a.max(b));
        } else if 0.0 < y_min || 0.0 > y_max {
            continue;
        }
        // Optional slanted corridor c_lo <= x + alpha*y <= c_hi
        if let Some((alpha, c_lo, c_hi)) = corridor {
            let coef_u = ct + alpha * st;
            let base = half_l * (1.0 + alpha) + v * (-st + alpha * ct);
            if coef_u.abs() > 1e-9 {
                let (a, b) = ((c_lo - base) / coef_u, (c_hi - base) / coef_u);
                u_lo = u_lo.max(a.min(b));
                u_hi = u_hi.min(a.max(b));
            } else if base < c_lo || base > c_hi {
                continue;
            }
        }
        if u_hi < u_lo {
            continue;
        }

        // Exact SAT forbidden interval computation for each nearby obstacle
        let mut forbidden: Vec<(f64, f64)> = Vec::new();
        let rho_u = 0.5 + 0.5 * step; // conservative for tilted vs upright
        for &(uc, e) in &nearby {
            // Fast check: exact SAT at u_lo..u_hi could overlap only near uc
            let mut a = uc - 1.5 - clr;
            let mut b = uc + 1.5 + clr;
            if e.angle.abs() < 1e-4 {
                // Closed-form exact forbidden interval for tilted square vs upright square e
                let r_t = 0.5 * (ct.abs() + st.abs()) + 0.5 * clr;
                let rho_xy = 0.5 * step + r_t;
                let rho_rot = 0.5 * step + 0.5 * step * (ct.abs() + st.abs());
                a = a.max(uc - rho_rot);
                b = b.min(uc + rho_rot);
                let ex_r = e.x - half_l + v * st;
                let ey_r = e.y - half_l - v * ct;
                if ct.abs() > 1e-9 {
                    let x1 = (ex_r - rho_xy) / ct;
                    let x2 = (ex_r + rho_xy) / ct;
                    a = a.max(x1.min(x2));
                    b = b.min(x1.max(x2));
                } else if ex_r.abs() >= rho_xy {
                    continue;
                }
                if st.abs() > 1e-9 {
                    let y1 = (ey_r - rho_xy) / st;
                    let y2 = (ey_r + rho_xy) / st;
                    a = a.max(y1.min(y2));
                    b = b.min(y1.max(y2));
                } else if ey_r.abs() >= rho_xy {
                    continue;
                }
                if a < b {
                    forbidden.push((a, b));
                }
            } else {
                // General rotated obstacle: sample forbidden span conservatively
                let _ = rho_u;
                let mut cur_a = f64::INFINITY;
                let mut cur_b = f64::NEG_INFINITY;
                let mut u_t = (uc - 1.6).max(u_lo - 0.1);
                let u_end = (uc + 1.6).min(u_hi + 0.1);
                while u_t <= u_end {
                    let sx = u_t * ct - v * st + half_l;
                    let sy = u_t * st + v * ct + half_l;
                    if sat_overlap_exact(Square { x: sx, y: sy, angle: theta }, e, step) > -1e-4 {
                        cur_a = cur_a.min(u_t - 0.05);
                        cur_b = cur_b.max(u_t + 0.05);
                    }
                    u_t += u_scan_step;
                }
                if cur_a < cur_b {
                    forbidden.push((cur_a, cur_b));
                }
            }
        }
        forbidden.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());

        // Merge forbidden intervals & pack maximal unit-spaced runs inside each free segment
        let mut cursor = u_lo;
        let mut segs: Vec<(f64, f64)> = Vec::new();
        for (a, b) in forbidden {
            if b <= cursor {
                continue;
            }
            if a > cursor {
                segs.push((cursor, a.min(u_hi)));
            }
            cursor = cursor.max(b);
            if cursor >= u_hi {
                break;
            }
        }
        if cursor <= u_hi + eps {
            segs.push((cursor, u_hi));
        }

        for (sl, sr) in segs {
            if sr < sl - 1e-9 {
                continue;
            }
            let len = (sr - sl).max(0.0);
            let m = (len / step).floor() as usize + 1;
            let span = (m - 1) as f64 * step;
            let u0 = sl + 0.5 * (len - span);
            for k_i in 0..m {
                let u = u0 + k_i as f64 * step;
                let x = u * ct - v * st + half_l;
                let y = u * st + v * ct + half_l;
                let sq = Square { x, y, angle: theta };
                if x >= r_box - 1e-9
                    && x <= l_box - r_box + 1e-9
                    && y >= r_box - 1e-9
                    && y <= l_box - r_box + 1e-9
                    && clears_all(sq, obstacles, step)
                {
                    out.push(sq);
                }
            }
        }
    }
    out
}

/// Per-row independent upright offset DP around `tilted` inside `[0, l_box]^2`.
/// Uses 5 monotone non-decreasing vertical offsets in `[0, f]` so consecutive rows NEVER collide,
/// maximizing left-flush + right-flush upright squares, followed by a greedy corner/gap sweep.
pub fn fill_upright_per_row(tilted: &[Square], l_box: f64, clr: f64) -> Vec<Square> {
    let side = 1.0 + clr;
    let k = l_box.floor() as usize;
    let f = (l_box - k as f64).max(0.0);
    let eps = 0.5 * clr;
    const NOFF: usize = 5;
    let offs = [0.0, 0.25 * f, 0.5 * f, 0.75 * f, f];

    // Precompute left-flush and right-flush upright rows for each (r, off_idx)
    let mut left_rows: Vec<[Vec<Square>; NOFF]> = Vec::with_capacity(k);
    let mut right_rows: Vec<[Vec<Square>; NOFF]> = Vec::with_capacity(k);

    for r in 0..k {
        let mut larr: [Vec<Square>; NOFF] = Default::default();
        let mut rarr: [Vec<Square>; NOFF] = Default::default();
        for oi in 0..NOFF {
            let y = 0.5 + r as f64 + offs[oi] + eps;
            if y + 0.5 > l_box + 1e-12 {
                continue;
            }
            for c in 0..k {
                let x = 0.5 + c as f64 + eps;
                if x + 0.5 > l_box {
                    break;
                }
                let s = Square { x, y, angle: 0.0 };
                if clears_all(s, tilted, side) {
                    larr[oi].push(s);
                } else {
                    break;
                }
            }
            for c in 0..k {
                let x = l_box - 0.5 - c as f64 - eps;
                if x - 0.5 < 0.0 {
                    break;
                }
                let s = Square { x, y, angle: 0.0 };
                if clears_all(s, tilted, side) {
                    rarr[oi].push(s);
                } else {
                    break;
                }
            }
        }
        left_rows.push(larr);
        right_rows.push(rarr);
    }

    // Solve monotone DP for left-flush continent
    let mut dp = vec![[0usize; NOFF]; k];
    let mut prev = vec![[0usize; NOFF]; k];
    if k > 0 {
        for oi in 0..NOFF {
            dp[0][oi] = left_rows[0][oi].len();
        }
        for r in 1..k {
            for oi in 0..NOFF {
                let mut best = 0usize;
                let mut bp = 0usize;
                for pi in 0..=oi {
                    if dp[r - 1][pi] > best {
                        best = dp[r - 1][pi];
                        bp = pi;
                    }
                }
                dp[r][oi] = best + left_rows[r][oi].len();
                prev[r][oi] = bp;
            }
        }
    }
    let mut placed: Vec<Square> = Vec::with_capacity(tilted.len() + k * k);
    placed.extend_from_slice(tilted);
    if k > 0 {
        let mut cur_oi = (0..NOFF).max_by_key(|&oi| dp[k - 1][oi]).unwrap_or(0);
        let mut chosen = vec![0usize; k];
        for r in (0..k).rev() {
            chosen[r] = cur_oi;
            cur_oi = prev[r][cur_oi];
        }
        for r in 0..k {
            placed.extend_from_slice(&left_rows[r][chosen[r]]);
        }
    }

    // Solve monotone DP for right-flush continent (avoiding overlap with left-flush rows)
    let mut dp_r = vec![[0usize; NOFF]; k];
    let mut prev_r = vec![[0usize; NOFF]; k];
    if k > 0 {
        for r in 0..k {
            for oi in 0..NOFF {
                let valid: Vec<Square> = right_rows[r][oi]
                    .iter()
                    .copied()
                    .filter(|&s| clears_all(s, &placed, side))
                    .collect();
                right_rows[r][oi] = valid;
            }
        }
        for oi in 0..NOFF {
            dp_r[0][oi] = right_rows[0][oi].len();
        }
        for r in 1..k {
            for oi in 0..NOFF {
                let mut best = 0usize;
                let mut bp = 0usize;
                for pi in 0..=oi {
                    if dp_r[r - 1][pi] > best {
                        best = dp_r[r - 1][pi];
                        bp = pi;
                    }
                }
                dp_r[r][oi] = best + right_rows[r][oi].len();
                prev_r[r][oi] = bp;
            }
        }
        let mut cur_oi = (0..NOFF).max_by_key(|&oi| dp_r[k - 1][oi]).unwrap_or(0);
        let mut chosen_r = vec![0usize; k];
        for r in (0..k).rev() {
            chosen_r[r] = cur_oi;
            cur_oi = prev_r[r][cur_oi];
        }
        for r in 0..k {
            placed.extend_from_slice(&right_rows[r][chosen_r[r]]);
        }
    }

    // Final greedy upright gap sweep (handles top/bottom end-cap wedges & interior notches)
    for r in 0..k {
        for &off in &[0.0, f] {
            let y = 0.5 + r as f64 + off + eps;
            if y + 0.5 > l_box {
                continue;
            }
            for c in 0..k {
                for &xoff in &[0.0, f] {
                    let x = 0.5 + c as f64 + xoff + eps;
                    if x + 0.5 > l_box {
                        continue;
                    }
                    let s = Square { x, y, angle: 0.0 };
                    if clears_all(s, &placed, side) {
                        placed.push(s);
                    }
                }
            }
        }
    }
    placed
}

/// Top up a slightly short candidate (`< n_target` by up to `max_add`) using top distance-transform voids.
fn top_up_to_n(mut sqs: Vec<Square>, n_target: usize, l_box: f64, max_add: usize) -> Option<Vec<Square>> {
    if sqs.len() >= n_target {
        return Some(trim_to_n(sqs, n_target, l_box));
    }
    let need = n_target - sqs.len();
    if need > max_add {
        return None;
    }
    let mut p_tmp = Packing { n: sqs.len(), squares: sqs.clone() };
    center_packing(&mut p_tmp);
    let voids = find_top_voids(&p_tmp, l_box + 0.12, 0.25, need + 6);
    if voids.len() < need {
        return None;
    }
    let half = 0.5 * l_box;
    for &(_, vx, vy) in voids.iter().take(need) {
        sqs.push(Square {
            x: vx + half,
            y: vy + half,
            angle: 0.0,
        });
    }
    Some(sqs)
}

/// Trim excess squares (> n_target) by dropping lowest-contact-degree corner/end-cap squares.
fn trim_to_n(mut sqs: Vec<Square>, n_target: usize, l_box: f64) -> Vec<Square> {
    if sqs.len() <= n_target {
        return sqs;
    }
    let mut scores: Vec<(usize, f64, usize)> = Vec::with_capacity(sqs.len());
    for i in 0..sqs.len() {
        let si = sqs[i];
        let mut deg = 0usize;
        for j in 0..sqs.len() {
            if i == j {
                continue;
            }
            let sj = sqs[j];
            let dx = sj.x - si.x;
            let dy = sj.y - si.y;
            if dx * dx + dy * dy <= 2.1 && sat_overlap_exact(si, sj, 1.05) > 0.0 {
                deg += 1;
            }
        }
        let d_center = (si.x - 0.5 * l_box).hypot(si.y - 0.5 * l_box);
        scores.push((deg, -d_center, i));
    }
    scores.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.partial_cmp(&b.1).unwrap()));
    let drop_cnt = sqs.len() - n_target;
    let mut drop_flag = vec![false; sqs.len()];
    for k in 0..drop_cnt {
        drop_flag[scores[k].2] = true;
    }
    let mut kept = Vec::with_capacity(n_target);
    for (i, s) in sqs.drain(..).enumerate() {
        if !drop_flag[i] {
            kept.push(s);
        }
    }
    kept
}

/// Constructor A: Parametric 1-Band Full-Span Oblique Band search (`k^2 + 1..5`, `f in [0.489, 0.56]`).
/// Uses exact-SAT row slicing + per-row upright DP + 1 refinement pass + void top-up!
pub fn search_one_band(
    n: usize,
    cur_l: f64,
    hopper_secs: f64,
    threads: usize,
    clearance: f64,
) -> Option<(Packing, f64, String)> {
    let clr = clearance.max(1.5e-13);
    let mut params: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    let thetas_deg = [20.5f64, 21.5, 22.5, 23.0, 23.4, 24.0];
    let deltas = [0.0, 0.04, 0.08, 0.14, 0.22];
    let widths = [8.5f64, 9.5, 10.5, 11.2, 12.0, 13.0];

    for &td in &thetas_deg {
        let th = td.to_radians();
        let alpha_mid = (0.5 * th).tan();
        for &da in &[-0.04f64, 0.0, 0.04] {
            let alpha = (alpha_mid + da).clamp(0.10, 0.34);
            for &w in &widths {
                if w > cur_l * 0.6 {
                    continue;
                }
                for &d in &deltas {
                    let l_seed = cur_l + d;
                    let c_mid = 0.5 * l_seed * (1.0 + alpha);
                    params.push((l_seed, th, alpha, w, c_mid));
                }
            }
        }
    }

    let max_seen = AtomicUsize::new(0);
    let mut built: Vec<(i32, f64, Packing)> = params
        .par_iter()
        .filter_map(|&(l_seed, th, alpha, w, c_mid)| {
            let tilted0 = slice_tilted_rows_exact(
                &[],
                l_seed,
                th,
                Some((alpha, c_mid - 0.5 * w, c_mid + 0.5 * w)),
                0.0,
                1e-4,
            );
            if tilted0.is_empty() {
                return None;
            }
            let all1 = fill_upright_per_row(&tilted0, l_seed, 1e-4);
            // Refinement pass: extract upright squares and re-slice tilted rows tighter!
            let upright1: Vec<Square> = all1.iter().copied().filter(|s| s.angle.abs() < 1e-4).collect();
            let tilted1 = slice_tilted_rows_exact(
                &upright1,
                l_seed,
                th,
                Some((alpha, c_mid - 0.5 * w - 0.6, c_mid + 0.5 * w + 0.6)),
                0.0,
                1e-4,
            );
            let best_all = if tilted1.len() > tilted0.len() {
                let mut comb = tilted1;
                comb.extend_from_slice(&upright1);
                comb
            } else {
                all1
            };
            max_seen.fetch_max(best_all.len(), Ordering::Relaxed);
            let shortfall = n as i32 - best_all.len() as i32;
            let sqs = top_up_to_n(best_all, n, l_seed, 12)?;
            let mut p = Packing { n, squares: sqs };
            center_packing(&mut p);
            Some((shortfall.max(0), l_seed, p))
        })
        .collect();

    if built.is_empty() {
        eprintln!(
            "[band-1b n={}] no parametric candidates reached n-12 (max_len={})",
            n,
            max_seen.load(Ordering::Relaxed)
        );
        return None;
    }
    built.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.partial_cmp(&b.1).unwrap()));
    built.truncate(36);

    let mut compacted: Vec<(f64, Packing)> = built
        .par_iter()
        .filter_map(|(_, l_seed, p)| {
            let mut lbfgs = Lbfgs::new(10);
            let unt = coarse_untangle(p, &mut lbfgs, *l_seed + 0.04, 110);
            let res = slp_quick_compact(&unt, clr)?;
            Some((res.l_side, res.packing))
        })
        .collect();
    compacted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    if let Some((best_l, _)) = compacted.first() {
        eprintln!(
            "[band-1b n={}] cur_L={:.8} max_raw={} screened={} best_1b_L={:.8} (gap={:+.3e})",
            n,
            cur_l,
            max_seen.load(Ordering::Relaxed),
            compacted.len(),
            best_l,
            best_l - cur_l
        );
        let mut best_win = None;
        for (_, cp) in compacted.iter().take(4) {
            if let Some(pol) = slp_polish(cp, clr) {
                if pol.l_side < cur_l - 1e-11
                    && best_win.as_ref().map(|w: &(Packing, f64, String)| pol.l_side < w.1).unwrap_or(true)
                {
                    best_win = Some((pol.packing, pol.l_side, "rust_band_1b".to_string()));
                }
            }
        }
        if hopper_secs > 0.0 && *best_l < cur_l + 0.03 {
            let seeds: Vec<Packing> = compacted.iter().take(3).map(|(_, p)| p.clone()).collect();
            let base = best_win.as_ref().map(|w| w.1).unwrap_or(cur_l);
            let hres = run_hopper(seeds, base, hopper_secs, threads, 1100 + n as u64, clr);
            if hres.improved && hres.best_l < cur_l - 1e-11 {
                best_win = Some((hres.best_packing, hres.best_l, "rust_band_1b_hopper".to_string()));
            }
        }
        return best_win;
    }
    eprintln!(
        "[band-1b n={}] built={} (max_raw={}) but 0 passed slp_quick_compact",
        n,
        built.len(),
        max_seen.load(Ordering::Relaxed)
    );
    None
}

/// Constructor C: Parametric Twin-Boundary 2-Band Generator (`f in [0.60, 0.77]`, 83.3% of gap!).
pub fn search_two_band(
    n: usize,
    cur_l: f64,
    hopper_secs: f64,
    threads: usize,
    clearance: f64,
) -> Option<(Packing, f64, String)> {
    let clr = clearance.max(1.5e-13);
    #[derive(Clone, Copy)]
    struct Spec {
        l_seed: f64,
        th1: f64,
        a1: f64,
        w1: f64,
        th2: f64,
        a2: f64,
        w2: f64,
        mode: u8,
    }
    let mut specs = Vec::new();
    let deltas = [0.0, 0.04, 0.09, 0.16, 0.24];

    for &td in &[18.5f64, 21.0, 22.0, 23.5, 24.3, 25.6, 26.4] {
        let th = td.to_radians();
        let a = (0.45 * th).tan();
        for &w in &[7.8f64, 8.8, 9.7, 10.6] {
            for &d in &deltas {
                specs.push(Spec { l_seed: cur_l + d, th1: th, a1: a, w1: w, th2: -th, a2: a, w2: w, mode: 0 });
            }
        }
    }
    for &td in &[19.0f64, 20.7, 22.0, 23.5] {
        let th = td.to_radians();
        let a = (0.45 * th).tan();
        for &w in &[8.5f64, 9.6, 10.8] {
            for &d in &deltas {
                specs.push(Spec { l_seed: cur_l + d, th1: th, a1: a, w1: w, th2: th, a2: a, w2: w, mode: 1 });
            }
        }
    }
    for &(t1d, w1, t2d, w2) in &[
        (18.0f64, 11.2f64, 21.0f64, 9.0f64),
        (18.2, 11.0, 27.0, 5.9),
        (19.0, 10.6, 22.0, 9.4),
        (21.5, 9.8, 24.0, 8.8),
    ] {
        let th1 = t1d.to_radians();
        let th2 = t2d.to_radians();
        for &d in &deltas {
            specs.push(Spec {
                l_seed: cur_l + d,
                th1,
                a1: (0.45 * th1).tan(),
                w1,
                th2: -th2,
                a2: (0.45 * th2).tan(),
                w2,
                mode: 2,
            });
        }
    }

    let max_seen = AtomicUsize::new(0);
    let mut built: Vec<(i32, f64, u8, Packing)> = specs
        .par_iter()
        .filter_map(|sp| {
            let l = sp.l_seed;
            let b1 = slice_tilted_rows_exact(
                &[],
                l,
                sp.th1,
                Some((sp.a1, 0.25 * sp.w1, 1.25 * sp.w1)),
                0.0,
                1e-4,
            );
            let mut tilted: Vec<Square> = b1
                .into_iter()
                .filter(|s| {
                    if sp.mode == 0 && s.y < l * 0.35 {
                        return false;
                    }
                    if sp.mode == 1 && s.y < sp.w2 * 0.85 && s.x > sp.w1 * 0.85 {
                        return false;
                    }
                    true
                })
                .collect();

            let b2_raw = slice_tilted_rows_exact(
                &[],
                l,
                sp.th2,
                Some((sp.a2, 0.25 * sp.w2, 1.25 * sp.w2)),
                0.0,
                1e-4,
            );
            for s in b2_raw {
                let sw = Square { x: s.y, y: s.x, angle: -s.angle };
                if sp.mode == 0 && sw.x < l * 0.35 {
                    continue;
                }
                if clears_all(sw, &tilted, 1.0 + 1e-4) {
                    tilted.push(sw);
                }
            }
            if tilted.len() < 40 {
                return None;
            }
            let all = fill_upright_per_row(&tilted, l, 1e-4);
            max_seen.fetch_max(all.len(), Ordering::Relaxed);
            let shortfall = (n as i32 - all.len() as i32).max(0);
            let sqs = top_up_to_n(all, n, l, 20)?;
            let mut p = Packing { n, squares: sqs };
            center_packing(&mut p);
            Some((shortfall, l, sp.mode, p))
        })
        .collect();

    if built.is_empty() {
        eprintln!(
            "[band-2b n={}] no parametric candidates reached n-20 (max_len={})",
            n,
            max_seen.load(Ordering::Relaxed)
        );
        return None;
    }
    built.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.partial_cmp(&b.1).unwrap()));
    let mut selected = Vec::new();
    for m in 0..=2u8 {
        for item in built.iter().filter(|x| x.2 == m).take(12) {
            selected.push(item.clone());
        }
    }

    let mut compacted: Vec<(f64, u8, Packing)> = selected
        .par_iter()
        .filter_map(|(_, l_seed, mode, p)| {
            let mut lbfgs = Lbfgs::new(10);
            let unt = coarse_untangle(p, &mut lbfgs, *l_seed + 0.05, 110);
            let res = slp_quick_compact(&unt, clr)?;
            Some((res.l_side, *mode, res.packing))
        })
        .collect();
    compacted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    if let Some((best_l, best_m, _)) = compacted.first() {
        eprintln!(
            "[band-2b n={}] cur_L={:.8} max_raw={} screened={} best_2b_L={:.8} (gap={:+.3e}, mode={})",
            n,
            cur_l,
            max_seen.load(Ordering::Relaxed),
            compacted.len(),
            best_l,
            best_l - cur_l,
            best_m
        );
        let mut best_win = None;
        for (_, m, cp) in compacted.iter().take(4) {
            if let Some(pol) = slp_polish(cp, clr) {
                if pol.l_side < cur_l - 1e-11
                    && best_win.as_ref().map(|w: &(Packing, f64, String)| pol.l_side < w.1).unwrap_or(true)
                {
                    best_win = Some((pol.packing, pol.l_side, format!("rust_band_2b_m{}", m)));
                }
            }
        }
        if hopper_secs > 0.0 && *best_l < cur_l + 0.04 {
            let seeds: Vec<Packing> = compacted.iter().take(4).map(|(_, _, p)| p.clone()).collect();
            let base = best_win.as_ref().map(|w| w.1).unwrap_or(cur_l);
            let hres = run_hopper(seeds, base, hopper_secs, threads, 2100 + n as u64, clr);
            if hres.improved && hres.best_l < cur_l - 1e-11 {
                best_win = Some((hres.best_packing, hres.best_l, "rust_band_2b_hopper".to_string()));
            }
        }
        return best_win;
    }
    eprintln!(
        "[band-2b n={}] built={} (max_raw={}) but 0 passed slp_quick_compact",
        n,
        selected.len(),
        max_seen.load(Ordering::Relaxed)
    );
    None
}

/// Constructor B: TRUE Diagonal-Row Period Surgery (e.g. `962 -> 901 -> 842 -> 785 -> 730`).
/// Clusters tilted squares into exact normal `v`-rows, deletes 1 COMPLETE tilted row (zero sliced rows!)
/// + rightmost upright column + matched left/right upright rows, shifts upper half along `(alpha, -1.0)`,
/// untangles seam adaptively, SLP-compacts, and runs Force-Guided Hopper!
pub fn oblique_ribbon_surgery(
    store_dir: &Path,
    from_n: usize,
    to_n: usize,
    hopper_secs: f64,
    threads: usize,
    clearance: f64,
) -> Result<Option<(Packing, f64, String)>, String> {
    let (mut src_p, src_l) = Packing::load_from_store_dir(store_dir, from_n)?;
    let (_, dst_cur_l) = Packing::load_from_store_dir(store_dir, to_n)?;
    src_p.canonicalize();
    let clr = clearance.max(1.5e-13);

    let tilted_idx: Vec<usize> = src_p
        .squares
        .iter()
        .enumerate()
        .filter(|(_, s)| s.angle.abs() > 0.1)
        .map(|(i, _)| i)
        .collect();
    if tilted_idx.is_empty() {
        eprintln!("[surgery {}->{}] source has no tilted ribbon", from_n, to_n);
        return Ok(None);
    }
    let mean_ang: f64 = tilted_idx.iter().map(|&i| src_p.squares[i].angle).sum::<f64>()
        / tilted_idx.len() as f64;
    let (sa, ca) = mean_ang.sin_cos();

    // Cluster tilted squares into exact v-rows (v = -x*sin + y*cos)
    let mut tv: Vec<(f64, usize)> = tilted_idx
        .iter()
        .map(|&i| {
            let s = src_p.squares[i];
            (-s.x * sa + s.y * ca, i)
        })
        .collect();
    tv.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    let mut rows: Vec<Vec<usize>> = Vec::new();
    for (v, idx) in tv {
        if let Some(last_row) = rows.last_mut() {
            let prev_idx = *last_row.last().unwrap();
            let ps = src_p.squares[prev_idx];
            let pv = -ps.x * sa + ps.y * ca;
            if v - pv > 0.5 {
                rows.push(vec![idx]);
            } else {
                last_row.push(idx);
            }
        } else {
            rows.push(vec![idx]);
        }
    }

    let r_lo = rows.len() / 4;
    let r_hi = (rows.len() * 3) / 4;
    let mut seeds: Vec<(f64, Packing)> = Vec::new();
    let target_l = (src_l - 1.0).max(dst_cur_l - 0.02);

    for r_cut in r_lo..=r_hi.min(rows.len().saturating_sub(1)) {
        let cut_row = &rows[r_cut];
        let mut del_flag = vec![false; src_p.n];
        let mut y_l_cut = f64::INFINITY;
        let mut y_r_cut = f64::NEG_INFINITY;
        let mut x_sum = 0.0;
        let mut x_min_r = f64::INFINITY;
        let mut x_max_r = f64::NEG_INFINITY;
        for &idx in cut_row {
            del_flag[idx] = true;
            let s = src_p.squares[idx];
            x_sum += s.x;
            if s.x < x_min_r {
                x_min_r = s.x;
                y_l_cut = s.y;
            }
            if s.x > x_max_r {
                x_max_r = s.x;
                y_r_cut = s.y;
            }
        }
        let x_mid = x_sum / cut_row.len() as f64;

        // Track which tilted rows are strictly above r_cut
        let mut above_tilted = vec![false; src_p.n];
        for r_i in (r_cut + 1)..rows.len() {
            for &idx in &rows[r_i] {
                above_tilted[idx] = true;
            }
        }

        // Delete rightmost upright column
        for (i, s) in src_p.squares.iter().enumerate() {
            if s.angle.abs() <= 0.1 && s.x > src_l - 1.08 {
                del_flag[i] = true;
            }
        }
        // Delete 1 upright row on left near y_l_cut and 1 upright row on right near y_r_cut
        for (i, s) in src_p.squares.iter().enumerate() {
            if s.angle.abs() > 0.1 || del_flag[i] {
                continue;
            }
            if s.x < x_mid && (s.y - y_l_cut).abs() < 0.52 {
                del_flag[i] = true;
            } else if s.x >= x_mid && (s.y - y_r_cut).abs() < 0.52 {
                del_flag[i] = true;
            }
        }

        for &alpha in &[0.0f64, 0.22] {
            let mut kept: Vec<Square> = Vec::with_capacity(src_p.n);
            for (i, &s) in src_p.squares.iter().enumerate() {
                if del_flag[i] {
                    continue;
                }
                if above_tilted[i] {
                    kept.push(Square {
                        x: s.x + alpha,
                        y: s.y - 1.0,
                        angle: s.angle,
                    });
                } else if s.angle.abs() <= 0.1 {
                    let y_thr = if s.x < x_mid { y_l_cut } else { y_r_cut };
                    let ny = if s.y > y_thr + 0.5 { s.y - 1.0 } else { s.y };
                    kept.push(Square { x: s.x, y: ny, angle: s.angle });
                } else {
                    kept.push(s);
                }
            }
            if let Some(adj) = top_up_to_n(kept, to_n, target_l + 0.08, 12) {
                let mut p = Packing { n: to_n, squares: adj };
                center_packing(&mut p);
                seeds.push((target_l + 0.08, p));
            }
        }
    }

    if seeds.is_empty() {
        eprintln!("[surgery {}->{}] 0 diagonal cuts reached near n={}", from_n, to_n, to_n);
        return Ok(None);
    }

    let mut compacted: Vec<(f64, Packing)> = seeds
        .par_iter()
        .filter_map(|(lb, p)| {
            let mut lbfgs = Lbfgs::new(10);
            let unt = coarse_untangle(p, &mut lbfgs, *lb, 150);
            let res = slp_quick_compact(&unt, clr)?;
            Some((res.l_side, res.packing))
        })
        .collect();
    compacted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    if let Some((best_l, _)) = compacted.first() {
        eprintln!(
            "[surgery {}->{}] dst_cur_L={:.8} src_L={:.8} rows={} cuts={} ok={} best_surg_L={:.8} (gap={:+.3e})",
            from_n,
            to_n,
            dst_cur_l,
            src_l,
            rows.len(),
            seeds.len(),
            compacted.len(),
            best_l,
            best_l - dst_cur_l
        );
        let mut best_win: Option<(Packing, f64, String)> = None;
        for (_, cp) in compacted.iter().take(4) {
            if let Some(pol) = slp_polish(cp, clr) {
                if pol.l_side < dst_cur_l - 1e-11
                    && best_win.as_ref().map(|w| pol.l_side < w.1).unwrap_or(true)
                {
                    best_win = Some((
                        pol.packing,
                        pol.l_side,
                        format!("rust_surgery({}->{})", from_n, to_n),
                    ));
                }
            }
        }
        if hopper_secs > 0.0 && *best_l < dst_cur_l + 0.04 {
            let hseeds: Vec<Packing> = compacted.iter().take(4).map(|(_, p)| p.clone()).collect();
            let base = best_win.as_ref().map(|w| w.1).unwrap_or(dst_cur_l);
            let hres = run_hopper(hseeds, base, hopper_secs, threads, 3100 + to_n as u64, clr);
            if hres.improved && hres.best_l < dst_cur_l - 1e-11 {
                best_win = Some((
                    hres.best_packing,
                    hres.best_l,
                    format!("rust_surgery_hopper({}->{})", from_n, to_n),
                ));
            }
        }
        return Ok(best_win);
    }
    eprintln!(
        "[surgery {}->{}] {} diagonal cuts generated, 0 passed slp_quick_compact",
        from_n,
        to_n,
        seeds.len()
    );
    Ok(None)
}

/// Constructor D: Cross-k Band-Gadget Donor Transfer (`donor -> target`) with per-row DP + void top-up.
pub fn cross_k_donor_transfer(
    store_dir: &Path,
    donor_n: usize,
    target_n: usize,
    hopper_secs: f64,
    threads: usize,
    clearance: f64,
) -> Result<Option<(Packing, f64, String)>, String> {
    let (mut donor_p, donor_l) = Packing::load_from_store_dir(store_dir, donor_n)?;
    let (_, target_cur_l) = Packing::load_from_store_dir(store_dir, target_n)?;
    donor_p.canonicalize();
    let clr = clearance.max(1.5e-13);

    let tilted_raw: Vec<Square> = donor_p
        .squares
        .iter()
        .copied()
        .filter(|s| s.angle.abs() > 0.05)
        .collect();
    if tilted_raw.is_empty() {
        return Ok(None);
    }

    let max_seen = AtomicUsize::new(0);
    let mut seeds = Vec::new();
    for &delta in &[0.0, 0.04, 0.09, 0.16, 0.25] {
        let l_box = target_cur_l + delta;
        let k_diff = (donor_l.floor() - target_cur_l.floor()).max(0.0);
        for &mode in &[0u8, 1, 2] {
            let mut tilted = Vec::new();
            for &s in &tilted_raw {
                let (nx, ny) = match mode {
                    0 => (s.x, s.y),
                    1 => (s.x - 0.5 * k_diff, s.y - 0.5 * k_diff),
                    _ => (s.x * (l_box / donor_l), s.y * (l_box / donor_l)),
                };
                let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
                if nx >= r && nx <= l_box - r && ny >= r && ny <= l_box - r {
                    let cand = Square { x: nx, y: ny, angle: s.angle };
                    if mode != 2 || clears_all(cand, &tilted, 1.0 + 1e-4) {
                        tilted.push(cand);
                    }
                }
            }
            if tilted.len() < 12 {
                continue;
            }
            let all = fill_upright_per_row(&tilted, l_box, 1e-4);
            max_seen.fetch_max(all.len(), Ordering::Relaxed);
            if let Some(sqs) = top_up_to_n(all, target_n, l_box, 16) {
                let mut p = Packing { n: target_n, squares: sqs };
                center_packing(&mut p);
                seeds.push((l_box, p));
            }
        }
    }

    if seeds.is_empty() {
        eprintln!(
            "[donor {}->{}] no seeds reached n-16 (max_len={})",
            donor_n,
            target_n,
            max_seen.load(Ordering::Relaxed)
        );
        return Ok(None);
    }

    let mut compacted: Vec<(f64, Packing)> = seeds
        .par_iter()
        .filter_map(|(l_box, p)| {
            let mut lbfgs = Lbfgs::new(10);
            let unt = coarse_untangle(p, &mut lbfgs, *l_box + 0.05, 110);
            let res = slp_quick_compact(&unt, clr)?;
            Some((res.l_side, res.packing))
        })
        .collect();
    compacted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    if let Some((best_l, _)) = compacted.first() {
        eprintln!(
            "[donor {}->{}] cur_L={:.8} max_raw={} seeds={} ok={} best_donor_L={:.8} (gap={:+.3e})",
            donor_n,
            target_n,
            target_cur_l,
            max_seen.load(Ordering::Relaxed),
            seeds.len(),
            compacted.len(),
            best_l,
            best_l - target_cur_l
        );
        let mut best_win: Option<(Packing, f64, String)> = None;
        for (_, cp) in compacted.iter().take(4) {
            if let Some(pol) = slp_polish(cp, clr) {
                if pol.l_side < target_cur_l - 1e-11
                    && best_win.as_ref().map(|w| pol.l_side < w.1).unwrap_or(true)
                {
                    best_win = Some((
                        pol.packing,
                        pol.l_side,
                        format!("rust_donor({}->{})", donor_n, target_n),
                    ));
                }
            }
        }
        if hopper_secs > 0.0 && *best_l < target_cur_l + 0.03 {
            let hseeds: Vec<Packing> = compacted.iter().take(4).map(|(_, p)| p.clone()).collect();
            let base = best_win.as_ref().map(|w| w.1).unwrap_or(target_cur_l);
            let hres = run_hopper(hseeds, base, hopper_secs, threads, 4100 + target_n as u64, clr);
            if hres.improved && hres.best_l < target_cur_l - 1e-11 {
                best_win = Some((
                    hres.best_packing,
                    hres.best_l,
                    format!("rust_donor_hopper({}->{})", donor_n, target_n),
                ));
            }
        }
        return Ok(best_win);
    }
    eprintln!(
        "[donor {}->{}] {} seeds generated (max_raw={}), 0 passed slp_quick_compact",
        donor_n,
        target_n,
        seeds.len(),
        max_seen.load(Ordering::Relaxed)
    );
    Ok(None)
}
