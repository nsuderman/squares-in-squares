use crate::closure::load_all_store;
use crate::geom::{max_overlap, measure_side, EnergyParams};
use crate::lbfgs::Lbfgs;
use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use crate::slp::{slp_compact_with_ctx, HighsCtx};
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[inline]
fn wrap_pi4(a: f64) -> f64 {
    let hp = std::f64::consts::FRAC_PI_2;
    let qp = std::f64::consts::FRAC_PI_4;
    let mut r = (a + qp) % hp;
    if r < 0.0 {
        r += hp;
    }
    r - qp
}

fn median_angle(mut angles: Vec<f64>) -> f64 {
    if angles.is_empty() {
        return 0.0;
    }
    angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    angles[angles.len() / 2]
}

fn canonicalize_clone(p: &Packing) -> Packing {
    let mut out = p.clone();
    out.canonicalize();
    out
}

fn find_void_sites(p: &Packing, l_box: f64, k_voids: usize, min_sep: f64) -> Vec<(f64, f64, f64)> {
    let step = 0.25;
    let hi = (l_box - 0.50).max(0.50);
    let mut cands: Vec<(f64, f64, f64, f64)> = Vec::new();
    let mut gy = 0.50;
    while gy <= hi + 1e-9 {
        let mut gx = 0.50;
        while gx <= hi + 1e-9 {
            let mut d_min = f64::INFINITY;
            let mut near_tilt = false;
            let mut tilt_angles = Vec::new();
            for s in &p.squares {
                let d = (s.x - gx).hypot(s.y - gy);
                if d < d_min {
                    d_min = d;
                }
                let wa = wrap_pi4(s.angle);
                if wa.abs() > 0.025 {
                    if d < 2.2 {
                        near_tilt = true;
                    }
                    if d < 2.5 {
                        tilt_angles.push(wa);
                    }
                }
            }
            let near_wall = gx <= 1.2 || gx >= l_box - 1.2 || gy <= 1.2 || gy >= l_box - 1.2;
            let bonus = if near_wall || near_tilt { 0.08 } else { 0.0 };
            let loc_ang = median_angle(tilt_angles);
            cands.push((d_min + bonus, gx, gy, loc_ang));
            gx += step;
        }
        gy += step;
    }
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut picked: Vec<(f64, f64, f64)> = Vec::with_capacity(k_voids);
    for (_, x, y, ang) in cands {
        if picked.iter().all(|&(px, py, _)| (px - x).hypot(py - y) >= min_sep) {
            picked.push((x, y, ang));
            if picked.len() >= k_voids {
                break;
            }
        }
    }
    picked
}

fn rank_high_stress_squares(p: &Packing, k: usize) -> Vec<usize> {
    let n = p.squares.len();
    let mut scored: Vec<(f64, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let a = p.squares[i];
        let mut sc = if wrap_pi4(a.angle).abs() > 0.025 {
            0.4
        } else {
            0.0
        };
        for j in 0..n {
            if i == j {
                continue;
            }
            let d = (a.x - p.squares[j].x).hypot(a.y - p.squares[j].y);
            if d < 1.35 {
                let pen = 1.35 - d;
                sc += pen * pen;
            }
        }
        scored.push((sc, i));
    }
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut picked: Vec<usize> = Vec::with_capacity(k);
    for (_, idx) in scored {
        let a = p.squares[idx];
        if picked
            .iter()
            .all(|&pi| (a.x - p.squares[pi].x).hypot(a.y - p.squares[pi].y) >= 1.5)
        {
            picked.push(idx);
            if picked.len() >= k {
                break;
            }
        }
    }
    picked
}

fn scale_and_clamp(sq: &mut [Square], from_l: f64, to_l: f64) {
    let sc = (to_l / from_l.max(1e-6)).max(1e-3);
    for s in sq.iter_mut() {
        s.angle = normalize_angle(s.angle);
        let (sa, ca) = s.angle.sin_cos();
        let r = 0.5 * (ca.abs() + sa.abs());
        let hi = (to_l - r).max(r);
        s.x = (s.x * sc).clamp(r, hi);
        s.y = (s.y * sc).clamp(r, hi);
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_rfom_full(
    store_dir: &Path,
    n: usize,
    max_voids: usize,
    max_drops: usize,
    max_teleports: usize,
    blind_only_grow: bool,
    threads: usize,
    clearance: f64,
    out_jsonl: &Path,
) -> Result<(), String> {
    let t0 = Instant::now();
    let store = load_all_store(store_dir);
    let (cur_raw, cur_l) = store
        .get(n)
        .and_then(|o| o.as_ref())
        .ok_or_else(|| format!("n={} not found in store {}", n, store_dir.display()))?;
    let cur_l = *cur_l;
    let cur_pack = canonicalize_clone(cur_raw);

    let mut jobs: Vec<(String, Packing, f64)> = Vec::new();

    // Move A (n - 1 -> n): Room-For-One-More void insertion (tight + loose tracks)
    if n >= 2 {
        if let Some((prev_raw, prev_l)) = store.get(n - 1).and_then(|o| o.as_ref()) {
            let prev_l = *prev_l;
            let prev_p = canonicalize_clone(prev_raw);
            let l_tight = (cur_l + 0.03).max(prev_l + 0.03);
            let l_loose = (cur_l + 0.10).max(prev_l + 0.10);
            let voids = find_void_sites(&prev_p, prev_l, max_voids, 1.6);
            for (vi, &(vx, vy, loc_ang)) in voids.iter().enumerate() {
                let alt_ang = if loc_ang.abs() > 0.05 {
                    loc_ang
                } else if vi < 16 {
                    0.39
                } else {
                    -0.39
                };
                let angs = [0.0, alt_ang];
                for (ai, &ang) in angs.iter().enumerate() {
                    let mut sq_t = prev_p.squares.clone();
                    sq_t.push(Square {
                        x: vx,
                        y: vy,
                        angle: normalize_angle(ang),
                    });
                    scale_and_clamp(&mut sq_t, prev_l, l_tight);
                    jobs.push((format!("rfom_growT_v{}_a{}", vi, ai), Packing { n, squares: sq_t }, l_tight));
                    if vi < 16 {
                        let mut sq_l = prev_p.squares.clone();
                        sq_l.push(Square {
                            x: vx,
                            y: vy,
                            angle: normalize_angle(ang),
                        });
                        scale_and_clamp(&mut sq_l, prev_l, l_loose);
                        jobs.push((format!("rfom_growL_v{}_a{}", vi, ai), Packing { n, squares: sq_l }, l_loose));
                    }
                }
            }
        }
    }

    // Move B (n + 1 -> n): High-Stress Drop-One
    if !blind_only_grow && n + 1 < store.len() && max_drops > 0 {
        if let Some((next_raw, next_l)) = store.get(n + 1).and_then(|o| o.as_ref()) {
            let next_l = *next_l;
            if next_l < cur_l + 0.035 {
                let next_p = canonicalize_clone(next_raw);
                let drops = rank_high_stress_squares(&next_p, max_drops);
                for idx in drops {
                    let mut sq = Vec::with_capacity(n);
                    for (i, &s) in next_p.squares.iter().enumerate() {
                        if i != idx {
                            sq.push(s);
                        }
                    }
                    jobs.push((format!("rfom_drop_{}", idx), Packing { n, squares: sq }, next_l));
                }
            }
        }
    }

    // Move C (n -> n): Non-Local 1-Square Teleport
    if !blind_only_grow && max_teleports > 0 {
        let drops = rank_high_stress_squares(&cur_pack, 10);
        let voids = find_void_sites(&cur_pack, cur_l, 6, 2.5);
        let l_s1 = cur_l + 0.035;
        let mut tele_added = 0usize;
        'outer: for &di in &drops {
            let da = cur_pack.squares[di];
            for (vi, &(vx, vy, loc_ang)) in voids.iter().enumerate() {
                if (da.x - vx).hypot(da.y - vy) < 3.0 {
                    continue;
                }
                let mut sq = Vec::with_capacity(n);
                for (i, &s) in cur_pack.squares.iter().enumerate() {
                    if i != di {
                        sq.push(s);
                    }
                }
                let ang = if loc_ang.abs() > 0.05 { loc_ang } else { 0.0 };
                sq.push(Square {
                    x: vx,
                    y: vy,
                    angle: normalize_angle(ang),
                });
                scale_and_clamp(&mut sq, cur_l, l_s1);
                jobs.push((format!("rfom_tele_{}_{}", di, vi), Packing { n, squares: sq }, l_s1));
                tele_added += 1;
                if tele_added >= max_teleports {
                    break 'outer;
                }
            }
        }
    }

    // Move D (n -> n): 4-square tilted-seam pocket ruin & refill
    if !blind_only_grow {
        let band_raw = median_angle(
            cur_pack
                .squares
                .iter()
                .filter_map(|s| {
                    let w = wrap_pi4(s.angle);
                    if w.abs() > 0.025 { Some(w) } else { None }
                })
                .collect(),
        );
        let band_ang = if band_raw.abs() > 0.05 { band_raw } else { 0.40 };
        let centers = rank_high_stress_squares(&cur_pack, 8);
        let l_s1 = cur_l + 0.03;
        for &c_idx in &centers {
            let ca = cur_pack.squares[c_idx];
            let mut dists: Vec<(f64, usize)> = cur_pack
                .squares
                .iter()
                .enumerate()
                .map(|(i, s)| ((s.x - ca.x).hypot(s.y - ca.y), i))
                .collect();
            dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            let nbrs: Vec<usize> = dists.iter().take(4).map(|&(_, i)| i).collect();
            for (v, &vang) in [band_ang, -band_ang, 0.0].iter().enumerate() {
                let mut sq = cur_pack.squares.clone();
                for (ni, &idx) in nbrs.iter().enumerate() {
                    // Deterministic small hash jitter in [-0.12, +0.12]
                    let h1 = (c_idx as u64)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add((idx as u64 + v as u64 * 31).wrapping_mul(1442695040888963407));
                    let h2 = h1.rotate_left(29).wrapping_mul(2685821657736338717);
                    let jx = (((h1 & 0xFFFF) as f64 / 32767.5) - 1.0) * 0.12;
                    let jy = (((h2 & 0xFFFF) as f64 / 32767.5) - 1.0) * 0.12;
                    let _ = ni;
                    sq[idx].x += jx;
                    sq[idx].y += jy;
                    sq[idx].angle = normalize_angle(vang);
                }
                scale_and_clamp(&mut sq, cur_l, l_s1);
                jobs.push((format!("rfom_ruin4_{}_v{}", c_idx, v), Packing { n, squares: sq }, l_s1));
            }
        }
    }

    let n_jobs = jobs.len();
    if n_jobs == 0 {
        return Err(format!("no rfom-full jobs generated for n={}", n));
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon build: {}", e))?;

    let near_cnt = AtomicUsize::new(0);
    let slp_cnt = AtomicUsize::new(0);
    let lb_l = (n as f64).sqrt();

    let params1 = EnergyParams {
        clearance: 1e-11,
        eps_abs: 1e-4,
        tau_smin: 0.015,
        wall_weight: 2.0,
        pair_weight: 1.0,
    };
    let params2a = EnergyParams {
        clearance: 1e-11,
        eps_abs: 1e-6,
        tau_smin: 3e-3,
        wall_weight: 2.0,
        pair_weight: 1.0,
    };
    let params2b = EnergyParams {
        clearance: 1e-11,
        eps_abs: 1e-8,
        tau_smin: 3e-4,
        wall_weight: 2.0,
        pair_weight: 1.0,
    };
    let params3 = EnergyParams {
        clearance: 1e-11,
        eps_abs: 1e-10,
        tau_smin: 1e-5,
        wall_weight: 2.0,
        pair_weight: 1.0,
    };

    let results: Vec<(String, f64, Packing)> = pool.install(|| {
        jobs.into_par_iter()
            .map_init(
                || (Lbfgs::new(10), HighsCtx::new()),
                |(lbfgs, ctx), (tag, mut p, l_s1)| {
                    p.canonicalize();
                    let mut x = p.to_vec();

                    // Stage 1: soft unfrozen full-box unjamming (skip for drop)
                    if !tag.starts_with("rfom_drop") {
                        lbfgs.minimize_fixed_l(&mut x, n, l_s1, &params1, 200, 1e-10);
                    }

                    // Stage 2a + 2b: 2-stage smooth joint (x, y, theta, L) unfrozen relaxation
                    let mut l_cur = l_s1;
                    lbfgs.minimize_joint_l(&mut x, n, &mut l_cur, &params2a, 0.040, 220);
                    lbfgs.minimize_joint_l(&mut x, n, &mut l_cur, &params2b, 0.012, 260);

                    // Stage 3: feasibility polish (NO box slamming!)
                    let p_mid = Packing::from_vec(n, &x);
                    let l_s3 = measure_side(&p_mid).max(lb_l) + 0.003;
                    lbfgs.minimize_fixed_l(&mut x, n, l_s3, &params3, 220, 1e-12);

                    let mut p_rel = Packing::from_vec(n, &x);
                    let mut ov = max_overlap(&p_rel.squares, 0.0);
                    let l_m = measure_side(&p_rel);

                    // Stage 4: inflate residual overlap to 100% feasible -> exact HiGHS Contact-LP
                    if ov < 0.015 && l_m < cur_l + 0.12 {
                        near_cnt.fetch_add(1, Ordering::Relaxed);
                        for _ in 0..2 {
                            if ov <= 0.0 {
                                break;
                            }
                            let mut min_x = f64::INFINITY;
                            let mut max_x = f64::NEG_INFINITY;
                            let mut min_y = f64::INFINITY;
                            let mut max_y = f64::NEG_INFINITY;
                            for s in &p_rel.squares {
                                min_x = min_x.min(s.x);
                                max_x = max_x.max(s.x);
                                min_y = min_y.min(s.y);
                                max_y = max_y.max(s.y);
                            }
                            let cx = 0.5 * (min_x + max_x);
                            let cy = 0.5 * (min_y + max_y);
                            let sc = 1.0 + (ov + 1e-6) / (1.0 - ov).max(0.5);
                            for s in &mut p_rel.squares {
                                s.x = cx + (s.x - cx) * sc;
                                s.y = cy + (s.y - cy) * sc;
                            }
                            ov = max_overlap(&p_rel.squares, 0.0);
                        }
                        if let Some(res) = slp_compact_with_ctx(ctx, &p_rel, clearance, 120, 0.020, 1e-11) {
                            let ov_fin = max_overlap(&res.packing.squares, 0.0);
                            if ov_fin <= 0.0 {
                                slp_cnt.fetch_add(1, Ordering::Relaxed);
                                return Some((tag, res.l_side, res.packing));
                            }
                        }
                    }
                    None
                },
            )
            .filter_map(|x| x)
            .collect()
    });

    let mut sorted = results;
    sorted.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

    let winners: Vec<&(String, f64, Packing)> = sorted
        .iter()
        .filter(|(_, l, _)| *l < cur_l - 1e-11)
        .take(3)
        .collect();

    for (tag, _, pk) in &winners {
        let rec = pk.to_candidate_record(&format!("rfom_{}", tag));
        append_candidate_jsonl(out_jsonl, &rec)?;
    }

    let n_near = near_cnt.load(Ordering::Relaxed);
    let n_slp = slp_cnt.load(Ordering::Relaxed);
    if let Some((btag, bl, _)) = sorted.first() {
        println!(
            "[rfom-full] n={:4} cur={:.6} jobs={} near={} slp_ok={} best_L={:.6} (delta={:+.6}) [{}] wins={} | {:.1}s",
            n, cur_l, n_jobs, n_near, n_slp, bl, bl - cur_l, btag, winners.len(), t0.elapsed().as_secs_f64()
        );
    } else {
        println!(
            "[rfom-full] n={:4} cur={:.6} jobs={} near={} slp_ok={} best_L=n/a wins=0 | {:.1}s",
            n, cur_l, n_jobs, n_near, n_slp, t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rfom_full_smoke_n11() {
        let store_dir = Path::new("../solutions/best");
        if !store_dir.exists() {
            return;
        }
        let out_jsonl = Path::new("/tmp/test_rfom_full_n11.jsonl");
        let _ = std::fs::remove_file(out_jsonl);
        let res = run_rfom_full(store_dir, 11, 8, 0, 0, true, 4, 1.5e-13, out_jsonl);
        assert!(res.is_ok(), "rfom-full failed on n=11: {:?}", res.err());
        let _ = std::fs::remove_file(out_jsonl);
    }
}
