use crate::geom::{max_overlap, max_violations, measure_side, EnergyParams};
use crate::lbfgs::Lbfgs;
use crate::model::Packing;

/// Ensure strict positive separation margin (>= clearance_min) for a packing at its current L,
/// or slightly expanded L if needed so official_metric.py (mpmath.iv) always certifies it.
pub fn certify_clearance(p: &Packing, clearance_min: f64, lbfgs: &mut Lbfgs) -> Option<(Packing, f64)> {
    let mut work = p.clone();
    work.canonicalize();
    let mut l_cur = measure_side(&work);

    // Quick check: already has >= clearance_min?
    if max_overlap(&work.squares, clearance_min) <= 0.0 {
        return Some((work, l_cur));
    }

    let try_clearances = [clearance_min, clearance_min * 3.0, 1e-10];
    for &clr in &try_clearances {
        let params = EnergyParams {
            clearance: clr,
            eps_abs: 1e-11,
            tau_smin: 1e-8,
            wall_weight: 2.0,
            pair_weight: 1.0,
        };
        for &pad in &[0.0, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7] {
            let mut x = work.to_vec();
            let target_l = l_cur + pad;
            let (_, ok) = lbfgs.minimize_fixed_l(&mut x, work.n, target_l, &params, 250, 1e-24);
            let mut cand = Packing::from_vec(work.n, &x);
            cand.canonicalize();
            if ok || max_overlap(&cand.squares, clearance_min) <= 0.0 {
                let l_new = measure_side(&cand);
                if max_overlap(&cand.squares, clearance_min) <= 0.0 {
                    return Some((cand, l_new));
                }
            }
            if ok {
                l_cur = target_l;
            }
        }
    }
    None
}

/// Aggressive squeeze: joint-L compaction followed by adaptive shrink + binary search bisection
/// and final clearance certification.
pub fn squeeze_packing(
    start: &Packing,
    lbfgs: &mut Lbfgs,
    joint_iters: usize,
    bisect_steps: usize,
    max_fixed_iters: usize,
    final_clearance: f64,
) -> Option<(Packing, f64)> {
    let mut p = start.clone();
    p.canonicalize();
    let n = p.n;
    let lb = (n as f64).sqrt();
    let mut l_box = measure_side(&p).max(lb);

    // Stage 1: gentle joint-L compaction (two stiffness rounds)
    let mut x = p.to_vec();
    if joint_iters > 0 {
        let params1 = EnergyParams {
            clearance: final_clearance * 2.0,
            eps_abs: 1e-8,
            tau_smin: 1e-5,
            wall_weight: 2.0,
            pair_weight: 1.0,
        };
        lbfgs.minimize_joint_l(&mut x, n, &mut l_box, &params1, 1e-3, joint_iters);

        let params2 = EnergyParams {
            clearance: final_clearance * 2.0,
            eps_abs: 1e-10,
            tau_smin: 1e-7,
            wall_weight: 2.0,
            pair_weight: 1.0,
        };
        lbfgs.minimize_joint_l(&mut x, n, &mut l_box, &params2, 1e-5, joint_iters / 2 + 20);
    }

    // Stage 2: establish a strictly feasible upper bound
    let tight_params = EnergyParams {
        clearance: final_clearance * 1.5,
        eps_abs: 1e-10,
        tau_smin: 1e-7,
        wall_weight: 2.0,
        pair_weight: 1.0,
    };

    let mut best_x = x.clone();
    let mut l_hi = l_box.max(measure_side(&Packing::from_vec(n, &x))).max(lb);
    let mut feasible = false;
    let (_, ok0) = lbfgs.minimize_fixed_l(&mut best_x, n, l_hi, &tight_params, max_fixed_iters, 1e-24);
    if ok0 {
        feasible = true;
    } else {
        // Escalate padding slightly until feasible
        for &pad in &[1e-7, 1e-6, 1e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 0.2] {
            let mut trial = x.clone();
            let try_l = l_hi + pad;
            let (_, ok) = lbfgs.minimize_fixed_l(&mut trial, n, try_l, &tight_params, max_fixed_iters, 1e-24);
            if ok {
                best_x = trial;
                feasible = true;
                break;
            }
        }
    }

    if !feasible {
        return None;
    }
    let mut best_p = Packing::from_vec(n, &best_x);
    best_p.canonicalize();
    l_hi = measure_side(&best_p);
    best_x = best_p.to_vec();

    // Stage 3: geometric shrink probing downward to bracket the true optimum
    let mut step = (l_hi - lb).min(0.02).max(1e-5);
    let mut l_lo = lb;
    let mut probe_count = 0;
    while probe_count < 16 && l_hi - l_lo > 1e-9 {
        let try_l = (l_hi - step).max(lb);
        if try_l >= l_hi - 1e-11 {
            break;
        }
        let mut trial = best_x.clone();
        // Scale centers linearly toward try_l to give a clean warm start
        let scale = try_l / l_hi;
        for i in 0..n {
            trial[3 * i] *= scale;
            trial[3 * i + 1] *= scale;
        }
        let (_, ok) = lbfgs.minimize_fixed_l(&mut trial, n, try_l, &tight_params, max_fixed_iters, 1e-24);
        probe_count += 1;
        if ok {
            let mut cand = Packing::from_vec(n, &trial);
            cand.canonicalize();
            let real_l = measure_side(&cand);
            if max_overlap(&cand.squares, final_clearance) <= 0.0 && real_l < l_hi {
                l_hi = real_l;
                best_x = cand.to_vec();
                step = (step * 1.5).min(l_hi - lb).min(0.05);
                continue;
            }
        }
        l_lo = try_l;
        break;
    }

    // Stage 4: binary search bisection with tighter softmin
    let ultra_params = EnergyParams {
        clearance: final_clearance * 1.2,
        eps_abs: 1e-11,
        tau_smin: 1e-8,
        wall_weight: 2.0,
        pair_weight: 1.0,
    };

    for _ in 0..bisect_steps {
        if l_hi - l_lo < 1e-9 {
            break;
        }
        let mid = 0.5 * (l_hi + l_lo);
        let mut trial = best_x.clone();
        let scale = mid / l_hi;
        for i in 0..n {
            trial[3 * i] *= scale;
            trial[3 * i + 1] *= scale;
        }
        let p_use = if l_hi - l_lo < 1e-4 {
            &ultra_params
        } else {
            &tight_params
        };
        let (_, ok) = lbfgs.minimize_fixed_l(&mut trial, n, mid, p_use, max_fixed_iters, 1e-24);
        if ok {
            let mut cand = Packing::from_vec(n, &trial);
            cand.canonicalize();
            let (ov, _) = max_violations(&cand.squares, measure_side(&cand) + 1e-9, final_clearance);
            if ov <= 0.0 {
                let real_l = measure_side(&cand);
                if real_l < l_hi {
                    l_hi = real_l;
                    best_x = cand.to_vec();
                    continue;
                }
            }
        }
        l_lo = mid;
    }

    let final_p = Packing::from_vec(n, &best_x);
    certify_clearance(&final_p, final_clearance, lbfgs)
}

/// Fast adaptive coarse untangler using smooth L-BFGS for seeds/jumps with large initial overlaps.
/// Progressively adds room if needed so overlap drops below ~1e-3 before handing off to HiGHS SLP.
pub fn coarse_untangle(
    start: &Packing,
    lbfgs: &mut Lbfgs,
    side_box: f64,
    max_iters: usize,
) -> Packing {
    let mut p = start.clone();
    p.canonicalize();
    let mut x = p.to_vec();
    let params = EnergyParams {
        clearance: 1e-4,
        eps_abs: 1e-6,
        tau_smin: 1e-4,
        wall_weight: 2.0,
        pair_weight: 1.0,
    };
    let mut l_use = side_box.max(measure_side(&p).min(side_box + 0.15));
    lbfgs.minimize_fixed_l(&mut x, p.n, l_use, &params, max_iters, 1e-10);
    let mut out = Packing::from_vec(p.n, &x);
    let mut ov = max_overlap(&out.squares, 0.0);

    for &extra in &[0.08, 0.22] {
        if ov <= 1e-3 {
            break;
        }
        l_use += extra;
        lbfgs.minimize_fixed_l(&mut x, p.n, l_use, &params, max_iters, 1e-10);
        out = Packing::from_vec(p.n, &x);
        ov = max_overlap(&out.squares, 0.0);
    }
    out.canonicalize();
    out
}

/// Fast squeeze variant for screening many candidates (e.g., neighbour transfer removals).
pub fn quick_compact(
    start: &Packing,
    lbfgs: &mut Lbfgs,
    final_clearance: f64,
) -> Option<(Packing, f64)> {
    squeeze_packing(start, lbfgs, 60, 8, 120, final_clearance)
}
