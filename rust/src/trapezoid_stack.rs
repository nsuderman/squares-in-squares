//! Exact Finite-`n` Bui-McClenagan Curved Right-Trapezoid Stack Constructor.
//!
//! References:
//!   - Rory McClenagan, arXiv:2602.01484 (Feb 2026)
//!   - Hong Duc Bui, arXiv:2508.04603 (Aug 2025)
//!
//! Key idea: real record wide bands exhibit continuous 6..20 deg angle curvature rather
//! than rigid single-angle strips. We solve the exact McClenagan boundary-matching angle
//! root `sec(psi) - 1 + tan(psi) = tan(psi + theta/2)` via Newton's method and construct
//! zero-overlap curved parallel-rod stacks in two modes:
//!   1. `single_curved`: one wall-adjacent curved band (targeting `d_above = 1..5`).
//!   2. `dual_curved_L`: two orthogonal curved bands along bottom + left walls.
//! Upright cores are packed on the 4 split-grid sublattices via fast exact conflict greedy.

use rayon::prelude::*;
use std::collections::HashSet;
use std::f64::consts::FRAC_PI_2;
use std::path::Path;
use std::time::Instant;

use crate::geom::sat_overlap_exact;
use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};

/// Solve McClenagan's exact boundary-matching angle equation:
///   `sec(psi) - 1 + tan(psi) - tan(psi + theta / 2) = 0`
/// for `psi in (0, pi/2 - theta/2)` via safeguarded Newton's method to `< 1e-13`.
pub fn solve_psi(theta: f64) -> f64 {
    let half_t = 0.5 * theta;
    let hi_lim = FRAC_PI_2 - half_t - 1e-6;
    let f = |psi: f64| -> f64 {
        let c = psi.cos();
        (1.0 / c) - 1.0 + psi.tan() - (psi + half_t).tan()
    };
    let df = |psi: f64| -> f64 {
        let c = psi.cos();
        let s = psi.sin();
        let cp = (psi + half_t).cos();
        (s / (c * c)) + (1.0 / (c * c)) - (1.0 / (cp * cp))
    };
    // Initial bracket via quick bisection on (0, hi_lim)
    let mut lo = 1e-9;
    let mut hi = hi_lim;
    let flo = f(lo);
    if flo.abs() < 1e-13 {
        return lo;
    }
    for _ in 0..8 {
        let mid = 0.5 * (lo + hi);
        if f(mid) * flo <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let mut psi = 0.5 * (lo + hi);
    for _ in 0..30 {
        let fv = f(psi);
        if fv.abs() < 1e-14 {
            break;
        }
        let dv = df(psi);
        let mut next = if dv.abs() > 1e-14 {
            psi - fv / dv
        } else {
            0.5 * (lo + hi)
        };
        if next <= lo || next >= hi {
            next = 0.5 * (lo + hi);
        }
        if f(next) * flo <= 0.0 {
            hi = next;
        } else {
            lo = next;
        }
        if (next - psi).abs() < 1e-14 {
            psi = next;
            break;
        }
        psi = next;
    }
    psi
}

/// Build a dense zero-overlap interior curved tilted-rod band bounded by slanted `v`-lines
/// centered at `v_center` with `n_rods` parallel-ish rods clipped ONLY by `[he, l_box - he]^2`.
/// Adjacent squares within each rod sit face-to-face (`step = 1.0 + 1e-6` along `(cos th, sin th)`),
/// while rod tilt `th_r` bends smoothly from `theta_start` to `theta_end`.
pub fn build_curved_band(
    l_box: f64,
    v_center: f64,
    n_rods: usize,
    theta_start: f64,
    theta_end: f64,
    power: f64,
    u_phase: f64,
) -> Vec<Square> {
    let mut sqs: Vec<Square> = Vec::new();
    if n_rods == 0 || l_box < 2.0 {
        return sqs;
    }
    let half_span = 0.5 * (n_rods as f64 - 1.0);
    let mut curv_extra = 0.0f64;
    let mut prev_th = theta_start;

    for r in 0..n_rods {
        let frac = if n_rods > 1 {
            (r as f64 / (n_rods - 1) as f64).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let th = (theta_start + (theta_end - theta_start) * frac.powf(power)).max(0.0);
        if r > 0 {
            curv_extra += 0.08 * (th - prev_th).abs();
        }
        let v_r = v_center + (r as f64 - half_span) * (1.0 + 1e-6) + curv_extra;
        let (st, ct) = th.sin_cos();
        let he = 0.5 * (ct.abs() + st.abs());

        // Range of u = x*ct + y*st covering [0, l_box]^2
        let u_min = -l_box * st.abs() - 1.0;
        let u_max = l_box * (ct.abs() + st.abs()) + 1.0;
        let step = 1.0 + 1e-6;
        let mut u = u_min + u_phase * step;
        while u <= u_max {
            let px = u * ct - v_r * st;
            let py = u * st + v_r * ct;
            if px >= he && px <= l_box - he && py >= he && py <= l_box - he {
                let cand = Square {
                    x: px,
                    y: py,
                    angle: th,
                };
                let ok = sqs.iter().all(|prev| {
                    (prev.x - cand.x).abs() >= 1.45
                        || (prev.y - cand.y).abs() >= 1.45
                        || sat_overlap_exact(cand, *prev, 1.0) <= 1e-10
                });
                if ok {
                    sqs.push(cand);
                }
            }
            u += step;
        }
        prev_th = th;
    }
    sqs
}

/// Exact McClenagan-stepped interior tilted-rod band using `solve_psi` angle decay across `n_rods`.
pub fn build_mcclenagan_band(
    l_box: f64,
    v_center: f64,
    n_rods: usize,
    phi0: f64,
    u_phase: f64,
) -> Vec<Square> {
    let mut sqs: Vec<Square> = Vec::new();
    if n_rods == 0 || l_box < 2.0 {
        return sqs;
    }
    let mut phi = phi0.clamp(0.08, 0.55);
    let half_span = 0.5 * (n_rods as f64 - 1.0);
    let mut curv_extra = 0.0f64;
    let mut prev_th = phi;

    for r in 0..n_rods {
        let th_step = (0.04 + 0.12 * phi).min(phi);
        let psi = solve_psi(th_step);
        let th = (phi - 0.35 * psi.min(0.40 * phi)).max(0.0);
        if r > 0 {
            curv_extra += 0.08 * (th - prev_th).abs();
        }
        let v_r = v_center + (r as f64 - half_span) * (1.0 + 1e-6) + curv_extra;
        let (st, ct) = th.sin_cos();
        let he = 0.5 * (ct.abs() + st.abs());

        let u_min = -l_box * st.abs() - 1.0;
        let u_max = l_box * (ct.abs() + st.abs()) + 1.0;
        let step = 1.0 + 1e-6;
        let mut u = u_min + u_phase * step;
        while u <= u_max {
            let px = u * ct - v_r * st;
            let py = u * st + v_r * ct;
            if px >= he && px <= l_box - he && py >= he && py <= l_box - he {
                let cand = Square {
                    x: px,
                    y: py,
                    angle: th,
                };
                let ok = sqs.iter().all(|prev| {
                    (prev.x - cand.x).abs() >= 1.45
                        || (prev.y - cand.y).abs() >= 1.45
                        || sat_overlap_exact(cand, *prev, 1.0) <= 1e-10
                });
                if ok {
                    sqs.push(cand);
                }
            }
            u += step;
        }
        prev_th = th;
        phi = (phi - 0.5 * psi * psi).max(0.0);
    }
    sqs
}

/// Fast split-grid upright packing around `tilted` squares in `[0, l_box]^2`.
/// Enumerates the 4 split-grid sublattices `(i + 0.5 + sx*f, j + 0.5 + sy*f)` and greedily
/// picks non-conflicting upright cells maximizing count while minimizing overlap vs `tilted`.
fn fill_upright_core(
    m: usize,
    l_box: f64,
    tilted: &[Square],
    need_up: usize,
    eps_seed: f64,
) -> Option<(Vec<Square>, f64, f64)> {
    let f = l_box - m as f64;
    if f <= 0.0 || f >= 1.0 {
        return None;
    }
    let mut cands: Vec<(f64, usize, usize, f64, f64)> = Vec::with_capacity(4 * m * m);
    for i in 0..m {
        for j in 0..m {
            for &(sx, sy) in &[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                let cx = i as f64 + 0.5 + sx * f;
                let cy = j as f64 + 0.5 + sy * f;
                if cx < 0.485 || cx > l_box - 0.485 || cy < 0.485 || cy > l_box - 0.485 {
                    continue;
                }
                let u = Square {
                    x: cx,
                    y: cy,
                    angle: 0.0,
                };
                let mut mx_ov = 0.0f64;
                let mut reject = false;
                for t in tilted {
                    if (t.x - cx).abs() >= 1.25 || (t.y - cy).abs() >= 1.25 {
                        continue;
                    }
                    let ov = sat_overlap_exact(u, *t, 1.0);
                    if ov > eps_seed {
                        reject = true;
                        break;
                    }
                    if ov > mx_ov {
                        mx_ov = ov;
                    }
                }
                if !reject {
                    cands.push((mx_ov, i, j, cx, cy));
                }
            }
        }
    }
    if cands.len() < need_up {
        return None;
    }

    // Try 4 clean fault-cut strategies + pure greedy low-overlap pick; take highest count
    let mut best_picks: Vec<(f64, f64, f64)> = Vec::new();
    let best_strat = |picks: &Vec<(f64, f64, f64)>| -> (usize, f64) {
        let s = picks.iter().map(|p| p.0).sum::<f64>();
        (picks.len(), -s)
    };

    // Strategy A: Best exact 2-cut (x_cut, y_cut) split-grid
    let mut grid_ov = vec![[f64::INFINITY; 4]; m * m];
    for i in 0..m {
        for j in 0..m {
            for (s_idx, &(sx, sy)) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].iter().enumerate() {
                let cx = i as f64 + 0.5 + sx * f;
                let cy = j as f64 + 0.5 + sy * f;
                if cx < 0.485 || cx > l_box - 0.485 || cy < 0.485 || cy > l_box - 0.485 {
                    continue;
                }
                let u = Square { x: cx, y: cy, angle: 0.0 };
                let mut mx_ov = 0.0f64;
                let mut ok = true;
                for t in tilted {
                    if (t.x - cx).abs() >= 1.25 || (t.y - cy).abs() >= 1.25 {
                        continue;
                    }
                    let ov = sat_overlap_exact(u, *t, 1.0);
                    if ov > eps_seed {
                        ok = false;
                        break;
                    }
                    if ov > mx_ov {
                        mx_ov = ov;
                    }
                }
                if ok {
                    grid_ov[i * m + j][s_idx] = mx_ov;
                }
            }
        }
    }
    let mut best_cut = (0usize, 0usize, 0usize);
    for xc in 0..=m {
        for yc in 0..=m {
            let mut cnt = 0usize;
            for i in 0..m {
                let sx = usize::from(i >= xc);
                for j in 0..m {
                    let sy = usize::from(j >= yc);
                    if grid_ov[i * m + j][sx + 2 * sy].is_finite() {
                        cnt += 1;
                    }
                }
            }
            if cnt > best_cut.0 {
                best_cut = (cnt, xc, yc);
            }
        }
    }
    if best_cut.0 > 0 {
        let (_, xc, yc) = best_cut;
        for i in 0..m {
            let sx = usize::from(i >= xc);
            for j in 0..m {
                let sy = usize::from(j >= yc);
                let ov = grid_ov[i * m + j][sx + 2 * sy];
                if ov.is_finite() {
                    best_picks.push((
                        ov,
                        i as f64 + 0.5 + sx as f64 * f,
                        j as f64 + 0.5 + sy as f64 * f,
                    ));
                }
            }
        }
    }

    // Strategy B: Pure overlap-sorted greedy conflict-free independent set
    cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut greedy: Vec<(f64, f64, f64)> = Vec::with_capacity(need_up + 16);
    let mut cell_used = vec![false; m * m];
    for &(ov, i, j, cx, cy) in &cands {
        if cell_used[i * m + j] {
            continue;
        }
        let clash = greedy
            .iter()
            .any(|&(_, gx, gy)| (gx - cx).abs() < 1.0 - 1e-4 && (gy - cy).abs() < 1.0 - 1e-4);
        if !clash {
            cell_used[i * m + j] = true;
            greedy.push((ov, cx, cy));
        }
    }
    if best_strat(&greedy) > best_strat(&best_picks) {
        best_picks = greedy;
    }

    if best_picks.len() < need_up {
        return None;
    }
    best_picks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    best_picks.truncate(need_up);
    let max_ov = best_picks.iter().map(|p| p.0).fold(0.0f64, f64::max);
    let sum_ov = best_picks.iter().map(|p| p.0).sum::<f64>();
    let sqs = best_picks
        .into_iter()
        .map(|(_, cx, cy)| Square {
            x: cx,
            y: cy,
            angle: 0.0,
        })
        .collect();
    Some((sqs, max_ov, sum_ov))
}

#[derive(Clone)]
struct TrapCand {
    mode: &'static str,
    w: f64,
    th_s: f64,
    th_e: f64,
    max_ov: f64,
    sum_ov: f64,
    l_tgt: f64,
    squares: Vec<Square>,
}

fn generate_for_puzzle(n: usize, cur_l: f64, deltas: &[f64], top_k: usize) -> Vec<TrapCand> {
    let m = cur_l.floor() as usize;
    let eps_seed = 0.06;
    let mut cands: Vec<TrapCand> = Vec::new();

    for &delta in deltas {
        let l_tgt = cur_l - delta;
        let f_tgt = l_tgt - m as f64;
        if f_tgt <= 0.02 || f_tgt >= 0.99 {
            continue;
        }

        // Mode 1: Single interior slanted curved band (`single_curved` + `mcclenagan`)
        for &n_rods in &[5usize, 7, 9, 11, 13, 15] {
            for &th_s_deg in &[18.0f64, 21.0, 24.0, 27.0] {
                let th_s = th_s_deg.to_radians();
                let (st, ct) = th_s.sin_cos();
                let v_mid = 0.5 * l_tgt * (ct - st);
                for &dv in &[-3.0f64, -1.5, 0.0, 1.5, 3.0] {
                    let v_c = v_mid + dv;
                    for &d_deg in &[2.0f64, 6.0, 10.0] {
                        let th_e_deg = (th_s_deg - d_deg).max(2.0);
                        for &u_ph in &[0.0f64, 0.5] {
                            let band = build_curved_band(
                                l_tgt,
                                v_c,
                                n_rods,
                                th_s,
                                th_e_deg.to_radians(),
                                1.2,
                                u_ph,
                            );
                            if band.len() >= n || band.is_empty() {
                                continue;
                            }
                            let need_up = n - band.len();
                            if let Some((up, mx, sm)) =
                                fill_upright_core(m, l_tgt, &band, need_up, eps_seed)
                            {
                                let mut all = band;
                                all.extend(up);
                                cands.push(TrapCand {
                                    mode: "single_curved",
                                    w: n_rods as f64,
                                    th_s: th_s_deg,
                                    th_e: th_e_deg,
                                    max_ov: mx,
                                    sum_ov: sm,
                                    l_tgt,
                                    squares: all,
                                });
                            }
                        }
                    }
                    // Also exact McClenagan Newton-recurrence interior band
                    let mband = build_mcclenagan_band(l_tgt, v_c, n_rods, th_s, 0.0);
                    if !mband.is_empty() && mband.len() < n {
                        let need_up = n - mband.len();
                        if let Some((up, mx, sm)) =
                            fill_upright_core(m, l_tgt, &mband, need_up, eps_seed)
                        {
                            let mut all = mband;
                            all.extend(up);
                            cands.push(TrapCand {
                                mode: "mcclenagan",
                                w: n_rods as f64,
                                th_s: th_s_deg,
                                th_e: 0.0,
                                max_ov: mx,
                                sum_ov: sm,
                                l_tgt,
                                squares: all,
                            });
                        }
                    }
                }
            }
        }

        // Mode 2: Dual narrower slanted bands (opposing / orthogonal angles anchored to opposite corners)
        for &nr1 in &[5usize, 7, 9] {
            for &nr2 in &[4usize, 6] {
                for &(ts1, te1) in &[(22.0f64, 16.0f64), (26.0, 18.0)] {
                    let th1 = ts1.to_radians();
                    let (s1, c1) = th1.sin_cos();
                    let v1 = 0.5 * l_tgt * (c1 - s1) - 0.28 * l_tgt;
                    let b1 = build_curved_band(l_tgt, v1, nr1, th1, te1.to_radians(), 1.2, 0.0);
                    for &(ts2, te2) in &[(24.0f64, 16.0f64), (28.0, 20.0)] {
                        let th2 = ts2.to_radians();
                        let (s2, c2) = th2.sin_cos();
                        let v2 = 0.5 * l_tgt * (c2 - s2) + 0.30 * l_tgt;
                        let b2_raw = build_curved_band(l_tgt, v2, nr2, th2, te2.to_radians(), 1.2, 0.5);
                        let b2: Vec<Square> = b2_raw
                            .into_iter()
                            .map(|q| Square {
                                x: q.y,
                                y: l_tgt - q.x,
                                angle: normalize_angle(FRAC_PI_2 - q.angle),
                            })
                            .collect();
                        if b1.len() + b2.len() >= n || b1.is_empty() || b2.is_empty() {
                            continue;
                        }
                        let mut p_max = 0.0f64;
                        let mut p_sum = 0.0f64;
                        for qa in &b1 {
                            for qb in &b2 {
                                if (qa.x - qb.x).abs() >= 1.45 || (qa.y - qb.y).abs() >= 1.45 {
                                    continue;
                                }
                                let ov = sat_overlap_exact(*qa, *qb, 1.0);
                                if ov > 0.0 {
                                    p_max = p_max.max(ov);
                                    p_sum += ov;
                                }
                            }
                        }
                        if p_max > eps_seed {
                            continue;
                        }
                        let mut tilted = b1.clone();
                        tilted.extend(b2);
                        let need_up = n - tilted.len();
                        if let Some((up, mx, sm)) =
                            fill_upright_core(m, l_tgt, &tilted, need_up, eps_seed)
                        {
                            tilted.extend(up);
                            cands.push(TrapCand {
                                mode: "dual_curved_L",
                                w: nr1 as f64 + 0.1 * nr2 as f64,
                                th_s: ts1,
                                th_e: te2,
                                max_ov: mx.max(p_max),
                                sum_ov: sm + p_sum,
                                l_tgt,
                                squares: tilted,
                            });
                        }
                    }
                }
            }
        }
    }

    cands.sort_by(|a, b| {
        a.max_ov
            .partial_cmp(&b.max_ov)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.l_tgt.partial_cmp(&b.l_tgt).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.sum_ov.partial_cmp(&b.sum_ov).unwrap_or(std::cmp::Ordering::Equal))
    });
    let mut seen: HashSet<(&'static str, i64, i64, i64)> = HashSet::new();
    let mut out = Vec::new();
    for c in cands {
        let key = (c.mode, (c.w * 2.0).round() as i64, c.th_s.round() as i64, c.th_e.round() as i64);
        if seen.insert(key) {
            out.push(c);
            if out.len() >= top_k {
                break;
            }
        }
    }
    out
}

pub fn run_trap_stack(
    store_dir: &Path,
    ns: &[usize],
    deltas: &[f64],
    top_k: usize,
    threads: usize,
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

    let rows: Vec<(usize, f64, Vec<TrapCand>)> = ns
        .par_iter()
        .filter_map(|&n| {
            let (_, cur_l) = Packing::load_from_store_dir(store_dir, n).ok()?;
            let cands = generate_for_puzzle(n, cur_l, deltas, top_k);
            Some((n, cur_l, cands))
        })
        .collect();

    let mut total_emitted = 0usize;
    for (n, cur_l, cands) in rows {
        let best_s = cands
            .first()
            .map(|c| format!("{} w={:.1} ({:.0}->{:.0}deg) mx={:.4}", c.mode, c.w, c.th_s, c.th_e, c.max_ov))
            .unwrap_or_else(|| "none".to_string());
        for c in &cands {
            let p = Packing {
                n,
                squares: c.squares.clone(),
            };
            let src = format!(
                "trap_{}_w{:.1}_t{:.0}to{:.0}_ov{:.4}",
                c.mode, c.w, c.th_s, c.th_e, c.max_ov
            );
            let rec = p.to_candidate_record(&src);
            append_candidate_jsonl(out_jsonl, &rec)?;
            total_emitted += 1;
        }
        println!(
            "  trap-stack n={:4} cur_L={:.5} emitted={:2} | best: {}",
            n,
            cur_l,
            cands.len(),
            best_s
        );
    }
    println!(
        "trap-stack DONE in {:.2}s | puzzles={} emitted={} out={}",
        t_all.elapsed().as_secs_f64(),
        ns.len(),
        total_emitted,
        out_jsonl.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::max_overlap;

    #[test]
    fn test_mcclenagan_psi_root() {
        for theta in [0.05f64, 0.15, 0.30] {
            let psi = solve_psi(theta);
            let resid = (1.0 / psi.cos() - 1.0 + psi.tan() - (psi + 0.5 * theta).tan()).abs();
            assert!(resid < 1e-12, "theta={} psi={} resid={}", theta, psi, resid);
        }
    }

    #[test]
    fn test_curved_band_zero_overlap() {
        let th_s = 26.0f64.to_radians();
        let v_mid = 0.5 * 20.5 * (th_s.cos() - th_s.sin());
        let band = build_curved_band(20.5, v_mid, 12, th_s, 11.0f64.to_radians(), 1.2, 0.0);
        assert!(band.len() >= 10, "expected >= 10 squares in curved band, got {}", band.len());
        let ov = max_overlap(&band, 0.0);
        assert!(ov <= 1e-9, "curved band overlap {} > 1e-9", ov);
    }

    #[test]
    fn test_trap_stack_generates_seeds_401() {
        let th_s = 22.0f64.to_radians();
        let v_mid = 0.5 * 20.53 * (th_s.cos() - th_s.sin());
        let cb = build_curved_band(20.53, v_mid, 9, th_s, 14.0f64.to_radians(), 1.2, 0.0);
        let mb = build_mcclenagan_band(20.53, v_mid, 9, th_s, 0.0);
        assert!(cb.len() >= 20, "curved band too small: {}", cb.len());
        assert!(mb.len() >= 20, "mcclenagan band too small: {}", mb.len());
        assert!(max_overlap(&cb, 0.0) <= 1e-9);
        assert!(max_overlap(&mb, 0.0) <= 1e-9);
    }
}
