use crate::dd_sat::center_packing;
use crate::geom::measure_side;
use crate::hopper::{find_top_voids, run_hopper};
use crate::lbfgs::Lbfgs;
use crate::model::{Packing, Square};
use crate::polish::coarse_untangle;
use crate::slp::{slp_compact_with_ctx, slp_polish, slp_quick_compact, HighsCtx};
use rayon::prelude::*;
use std::path::Path;

/// Check if a packing is a pure axis-aligned integer grid (e.g. n=820 at L=29.0).
/// Removing one square from such a grid has zero angle gradient and cannot break below k.
pub fn is_pure_integer_grid(p: &Packing) -> bool {
    let l = measure_side(p);
    if (l - l.round()).abs() > 1e-6 {
        return false;
    }
    p.squares.iter().all(|s| s.angle.abs() < 1e-4)
}

/// Remove one square from `p` (size n+1) returning a packing of size n.
pub fn remove_square(p: &Packing, idx: usize) -> Packing {
    let mut sqs = Vec::with_capacity(p.n - 1);
    for (i, &s) in p.squares.iter().enumerate() {
        if i != idx {
            sqs.push(s);
        }
    }
    let mut out = Packing {
        n: p.n - 1,
        squares: sqs,
    };
    center_packing(&mut out);
    out
}

/// Select all near-band + tilted + high-dual-force squares in `p` for (n+1) -> n removal screening.
pub fn select_removal_candidates(p: &Packing, forces: &[f64], max_cands: usize) -> Vec<usize> {
    let tilted: Vec<usize> = p
        .squares
        .iter()
        .enumerate()
        .filter(|(_, s)| s.angle.abs() > 0.03)
        .map(|(i, _)| i)
        .collect();

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in &p.squares {
        let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
        min_x = min_x.min(s.x - r);
        max_x = max_x.max(s.x + r);
        min_y = min_y.min(s.y - r);
        max_y = max_y.max(s.y + r);
    }

    let mut scored: Vec<(f64, usize)> = Vec::with_capacity(p.n);
    for (i, s) in p.squares.iter().enumerate() {
        let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
        let d_wall = (s.x - r - min_x)
            .min(max_x - (s.x + r))
            .min(s.y - r - min_y)
            .min(max_y - (s.y + r))
            .max(0.0);

        let mut score = 0.0;
        let f_i = forces.get(i).copied().unwrap_or(0.0);
        // Strong reward for KKT load-bearing squares
        score += 10.0 * f_i;
        if s.angle.abs() > 0.03 {
            score += 4.0;
        }
        if d_wall < 0.03 {
            score += 3.0;
        }
        let mut min_td2 = f64::INFINITY;
        for &ti in &tilted {
            let ts = p.squares[ti];
            let dx = s.x - ts.x;
            let dy = s.y - ts.y;
            let d2 = dx * dx + dy * dy;
            if d2 < min_td2 {
                min_td2 = d2;
            }
        }
        if min_td2 <= 2.5 * 2.5 {
            score += 2.5;
        }
        scored.push((score, i));
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    scored
        .into_iter()
        .take(max_cands.min(p.n))
        .map(|(_, i)| i)
        .collect()
}

/// Upgraded 3-stage downward (n+1) -> n transfer:
/// 1. Skip pure integer grids (like n=820). Extract KKT dual forces via 1 SLP solve.
/// 2. Screen all near-band + tilted + high-force removals in parallel with SLP quick compact.
/// 3. Promote top distinct-basin starts within `cur_L + 6e-3` into Force-Guided Wider-Move Hopper!
pub fn run_removal_transfer(
    store_dir: &Path,
    n: usize,
    all_removals: bool,
    max_candidates: usize,
    hopper_seconds: f64,
    threads: usize,
    clearance: f64,
) -> Result<Option<(Packing, f64, String)>, String> {
    if n >= 1000 {
        return Ok(None);
    }
    let (_, cur_l) = Packing::load_from_store_dir(store_dir, n)?;
    let (mut next_p, next_l) = Packing::load_from_store_dir(store_dir, n + 1)?;
    center_packing(&mut next_p);

    if is_pure_integer_grid(&next_p) {
        eprintln!("[transfer n={}] skipping pure integer grid n+1={}", n, n + 1);
        return Ok(None);
    }

    let clr = clearance.max(1.5e-13);
    // Get KKT dual forces on n+1
    let forces = {
        let mut ctx = HighsCtx::new();
        ctx.set_time_limit(2.0);
        slp_compact_with_ctx(&mut ctx, &next_p, clr, 3, 1e-4, 1e-9)
            .map(|r| r.forces)
            .unwrap_or_else(|| vec![1.0 / next_p.n as f64; next_p.n])
    };

    let cand_indices: Vec<usize> = if all_removals || next_p.n <= 120 {
        (0..next_p.n).collect()
    } else {
        select_removal_candidates(&next_p, &forces, max_candidates)
    };

    let mut screened: Vec<(f64, usize, Packing)> = cand_indices
        .par_iter()
        .filter_map(|&idx| {
            let sub = remove_square(&next_p, idx);
            let res = slp_quick_compact(&sub, clr)?;
            Some((res.l_side, idx, res.packing))
        })
        .collect();

    if screened.is_empty() {
        return Ok(None);
    }
    screened.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    let top_l = screened[0].0;
    eprintln!(
        "[transfer n={}] cur_L={:.8} next_L={:.8} screened={} best_comp_L={:.8} (gap={:+.3e})",
        n, cur_l, next_l, screened.len(), top_l, top_l - cur_l
    );

    // Direct polish of up to 4 distinct-basin starts & promote up to 4 distinct basins into Hopper
    let mut best_win: Option<(Packing, f64, String)> = None;
    let mut promo_seeds: Vec<Packing> = Vec::new();
    let mut seen_promo_basin: std::collections::HashSet<i64> = std::collections::HashSet::new();
    let mut seen_pol_basin: std::collections::HashSet<i64> = std::collections::HashSet::new();
    let mut pol_done = 0usize;
    for &(cl, idx, ref cp) in screened.iter().take(24) {
        let bkey = (cl * 1e5).round() as i64;
        if promo_seeds.len() < 4 && cl < cur_l + 1.2e-2 && seen_promo_basin.insert(bkey) {
            promo_seeds.push(cp.clone());
        }
        if pol_done < 4 && cl < cur_l + 5e-4 && seen_pol_basin.insert(bkey) {
            pol_done += 1;
            if let Some(pol) = slp_polish(cp, clr) {
                if pol.l_side < cur_l - 1e-11
                    && best_win.as_ref().map(|w| pol.l_side < w.1).unwrap_or(true)
                {
                    best_win = Some((
                        pol.packing,
                        pol.l_side,
                        format!("rust_slp_transfer_rem(from={},rm={})", n + 1, idx),
                    ));
                }
            }
        }
        if promo_seeds.len() >= 4 && pol_done >= 4 {
            break;
        }
    }

    // Promote top hole-basin seeds into Force-Guided Wider-Move Hopper even if comp_L > cur_L!
    if hopper_seconds > 0.0 && !promo_seeds.is_empty() {
        let base_for_hopper = best_win.as_ref().map(|w| w.1).unwrap_or(cur_l);
        let hres = run_hopper(promo_seeds, base_for_hopper, hopper_seconds, threads, 900 + n as u64, clr);
        if hres.improved && hres.best_l < cur_l - 1e-11 {
            if best_win.as_ref().map(|w| hres.best_l < w.1).unwrap_or(true) {
                best_win = Some((
                    hres.best_packing,
                    hres.best_l,
                    format!("rust_transfer_hopper(from={})", n + 1),
                ));
            }
        }
    }

    Ok(best_win)
}

/// Upward (n-1) -> n distance-transform void insertion transfer.
pub fn run_insertion_transfer(
    store_dir: &Path,
    n: usize,
    clearance: f64,
) -> Result<Option<(Packing, f64, String)>, String> {
    if n <= 1 {
        return Ok(None);
    }
    let (_, cur_l) = Packing::load_from_store_dir(store_dir, n)?;
    let (mut prev_p, prev_l) = Packing::load_from_store_dir(store_dir, n - 1)?;
    center_packing(&mut prev_p);

    let clr = clearance.max(1.5e-13);
    let l_init = (prev_l + 0.06).min(cur_l + 0.04);
    let scale = l_init / prev_l.max(1.0);
    let mut expanded = prev_p.clone();
    for s in &mut expanded.squares {
        s.x *= scale;
        s.y *= scale;
    }

    let voids = find_top_voids(&expanded, l_init, 0.25, 10);
    let dom_ang = prev_p
        .squares
        .iter()
        .filter(|s| s.angle.abs() > 0.05)
        .map(|s| s.angle)
        .next()
        .unwrap_or(0.38);

    let mut seeds = Vec::new();
    for &(_, vx, vy) in &voids {
        for &ang in &[0.0, dom_ang, -dom_ang] {
            let mut sqs = expanded.squares.clone();
            sqs.push(Square { x: vx, y: vy, angle: ang });
            seeds.push(Packing { n, squares: sqs });
        }
    }

    let mut results: Vec<(f64, Packing)> = seeds
        .par_iter()
        .filter_map(|seed| {
            let mut lbfgs = Lbfgs::new(10);
            let unt = coarse_untangle(seed, &mut lbfgs, l_init + 0.03, 60);
            let res = slp_quick_compact(&unt, clr)?;
            Some((res.l_side, res.packing))
        })
        .collect();
    results.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    if let Some((best_l, best_p)) = results.first() {
        eprintln!(
            "[insert n={}] cur_L={:.8} prev_L={:.8} best_ins_L={:.8} (gap={:+.3e})",
            n, cur_l, prev_l, best_l, best_l - cur_l
        );
        if *best_l < cur_l + 2e-3 {
            if let Some(pol) = slp_polish(best_p, clr) {
                if pol.l_side < cur_l - 1e-11 {
                    return Ok(Some((
                        pol.packing,
                        pol.l_side,
                        format!("rust_slp_insert(from={})", n - 1),
                    )));
                }
            }
        }
    }
    Ok(None)
}
