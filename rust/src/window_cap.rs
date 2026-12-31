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
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone)]
pub struct WindowCapSeed {
    pub donor_n: usize,
    pub l_sub: f64,
    pub need: usize,
    pub sum_prot: f64,
    pub is_expand: bool,
    pub squares: Vec<Square>,
    pub prots: Vec<f64>,
    pub tag: String,
}

#[inline]
fn sq_prot(x: f64, y: f64, angle: f64, ox: f64, oy: f64, l_sub: f64) -> f64 {
    let r = 0.5 * (angle.cos().abs() + angle.sin().abs());
    let lx = x - ox;
    let ly = y - oy;
    (0.0f64)
        .max(-(lx - r))
        .max((lx + r) - l_sub)
        .max(-(ly - r))
        .max((ly + r) - l_sub)
}

fn build_origin_candidates(span: f64, f_m: f64) -> Vec<f64> {
    let mut raw = Vec::new();
    let max_i = span.floor().max(0.0) as i32;
    for i in 0..=max_i {
        raw.push(i as f64);
        raw.push(span - i as f64);
        raw.push(i as f64 + f_m);
    }
    let max_h = (span * 2.0).floor().max(0.0) as i32;
    for j in 0..=max_h {
        raw.push(j as f64 * 0.5);
    }
    raw.retain(|&x| x >= -1e-6 && x <= span + 1e-6);
    raw.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut out: Vec<f64> = Vec::with_capacity(raw.len());
    for x in raw {
        let clamped = x.clamp(0.0, span.max(0.0));
        if out.last().map(|&p| (clamped - p).abs() > 1e-5).unwrap_or(true) {
            out.push(clamped);
        }
    }
    out
}

/// Collect soft sub-window peel (Mode A) and soft L-border expand (Mode B) seeds for target `n`.
pub fn collect_window_cap_seeds(
    store: &[Option<(Packing, f64)>],
    n: usize,
    cur_l: f64,
    max_need: usize,
    max_seeds: usize,
) -> Vec<WindowCapSeed> {
    let k_n = (cur_l + 1e-9).floor() as usize;
    let f_cur = (cur_l - k_n as f64).max(0.0);
    let mut seeds_a: Vec<WindowCapSeed> = Vec::new();
    let mut seeds_b: Vec<WindowCapSeed> = Vec::new();

    let mut prot_buf: Vec<(f64, usize)> = Vec::with_capacity(1024);

    for m in 1..store.len() {
        if m == n {
            continue;
        }
        let Some((p_raw, l_m_ref)) = &store[m] else {
            continue;
        };
        let l_m = *l_m_ref;
        let k_m = (l_m + 1e-9).floor() as usize;
        let f_m = (l_m - k_m as f64).max(0.0);
        // Skip trivial exact-integer square grids (f_m < 0.05); k^2 + d cannot fit in k.0!
        if f_m < 0.05 || f_m >= f_cur - 1e-5 {
            continue;
        }
        let l_sub = k_n as f64 + f_m;
        if l_sub >= cur_l - 1e-5 {
            continue;
        }

        if k_m > k_n && m >= n {
            // Mode A: Soft Window Peel
            let span = (l_m - l_sub).max(0.0);
            let mut p = p_raw.clone();
            p.canonicalize();
            let cands_o = build_origin_candidates(span, f_m);
            let mut donor_best: Vec<(f64, usize, f64, f64)> = Vec::with_capacity(4);

            // Precompute half-extents for fast inner loop
            let hes: Vec<f64> = p
                .squares
                .iter()
                .map(|s| 0.5 * (s.angle.cos().abs() + s.angle.sin().abs()))
                .collect();

            for &ox in &cands_o {
                for &oy in &cands_o {
                    let mut inside_cnt = 0usize;
                    prot_buf.clear();
                    for (idx, s) in p.squares.iter().enumerate() {
                        let r = hes[idx];
                        let lx = s.x - ox;
                        let ly = s.y - oy;
                        let pr = (0.0f64)
                            .max(-(lx - r))
                            .max((lx + r) - l_sub)
                            .max(-(ly - r))
                            .max((ly + r) - l_sub);
                        if pr <= 1e-5 {
                            inside_cnt += 1;
                        }
                        prot_buf.push((pr, idx));
                    }
                    let need = n.saturating_sub(inside_cnt);
                    if need > max_need {
                        continue;
                    }
                    // Select `n` smallest protrusions in O(m)
                    if n < prot_buf.len() {
                        prot_buf.select_nth_unstable_by(n - 1, |a, b| {
                            a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                        });
                    }
                    let mut sum_prot = 0.0f64;
                    for &(pr, _) in prot_buf.iter().take(n) {
                        if pr > 1e-5 {
                            sum_prot += pr;
                        }
                    }
                    if sum_prot > 2.6 {
                        continue;
                    }
                    // Keep top 2 well-separated windows per donor
                    let too_close = donor_best.iter().any(|&(_, _, bx, by)| {
                        (bx - ox).abs() < 0.25 && (by - oy).abs() < 0.25
                    });
                    if too_close {
                        if let Some(pos) = donor_best.iter().position(|&(_, _, bx, by)| {
                            (bx - ox).abs() < 0.25 && (by - oy).abs() < 0.25
                        }) {
                            if (sum_prot, need) < (donor_best[pos].0, donor_best[pos].1) {
                                donor_best[pos] = (sum_prot, need, ox, oy);
                            }
                        }
                    } else {
                        donor_best.push((sum_prot, need, ox, oy));
                        donor_best.sort_by(|a, b| {
                            a.0.partial_cmp(&b.0)
                                .unwrap_or(std::cmp::Ordering::Equal)
                                .then_with(|| a.1.cmp(&b.1))
                        });
                        if donor_best.len() > 2 {
                            donor_best.pop();
                        }
                    }
                }
            }

            for (sum_prot, need, ox, oy) in donor_best {
                prot_buf.clear();
                for (idx, s) in p.squares.iter().enumerate() {
                    let pr = sq_prot(s.x, s.y, s.angle, ox, oy, l_sub);
                    prot_buf.push((pr, idx));
                }
                prot_buf.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                let mut squares = Vec::with_capacity(n);
                let mut prots = Vec::with_capacity(n);
                for &(pr, idx) in prot_buf.iter().take(n) {
                    let s = p.squares[idx];
                    squares.push(Square {
                        x: s.x - ox,
                        y: s.y - oy,
                        angle: normalize_angle(s.angle),
                    });
                    prots.push(pr);
                }
                seeds_a.push(WindowCapSeed {
                    donor_n: m,
                    l_sub,
                    need,
                    sum_prot,
                    is_expand: false,
                    squares,
                    prots,
                    tag: format!("wp{}_o{:.1}_{:.1}_nd{}", m, ox, oy, need),
                });
            }
        } else if k_m < k_n && m > k_m * k_m {
            // Mode B: Soft L-Border Expand (non-trivial d_m >= 1 donors only)
            let dk = k_n - k_m;
            let tot = m + k_n * k_n - k_m * k_m;
            if tot <= n && n - tot <= 3 {
                let need = n - tot;
                let mut p = p_raw.clone();
                p.canonicalize();
                let mut squares = Vec::with_capacity(tot);
                let mut prots = Vec::with_capacity(tot);
                for s in &p.squares {
                    squares.push(Square {
                        x: s.x,
                        y: s.y,
                        angle: normalize_angle(s.angle),
                    });
                    prots.push(0.0);
                }
                // Right upright columns: dk x k_m
                for c in 0..dk {
                    let ux = l_m + 0.5 + c as f64;
                    for j in 0..k_m {
                        squares.push(Square {
                            x: ux,
                            y: j as f64 + 0.5,
                            angle: 0.0,
                        });
                        prots.push(0.0);
                    }
                }
                // Top upright rows: k_n x dk
                for r in 0..dk {
                    let uy = l_m + 0.5 + r as f64;
                    for i in 0..k_n {
                        squares.push(Square {
                            x: i as f64 + 0.5,
                            y: uy,
                            angle: 0.0,
                        });
                        prots.push(0.0);
                    }
                }
                seeds_b.push(WindowCapSeed {
                    donor_n: m,
                    l_sub,
                    need,
                    sum_prot: 0.0,
                    is_expand: true,
                    squares,
                    prots,
                    tag: format!("lx{}_dk{}_nd{}", m, dk, need),
                });
            }
        }
    }

    let seed_key = |a: &WindowCapSeed, b: &WindowCapSeed| {
        let a_zero = a.need == 0;
        let b_zero = b.need == 0;
        b_zero.cmp(&a_zero).then_with(|| {
            // Prefer low protrusion, small need, and realistic f_m near f_cur (not tiny unreachable f_m!)
            let sa = a.sum_prot + 0.25 * a.need as f64 + 6.0 * (a.l_sub - cur_l);
            let sb = b.sum_prot + 0.25 * b.need as f64 + 6.0 * (b.l_sub - cur_l);
            sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
        })
    };
    seeds_a.sort_by(seed_key);
    seeds_b.sort_by(seed_key);

    // Reserve up to 3/4 of budget for Mode A (soft window peel) and 1/4 for Mode B (soft L-border expand)
    let cap_b = (max_seeds / 4).min(seeds_b.len());
    let cap_a = max_seeds.saturating_sub(cap_b).min(seeds_a.len());
    let mut seeds = Vec::with_capacity(max_seeds);
    seeds.extend(seeds_a.drain(..cap_a));
    seeds.extend(seeds_b.drain(..cap_b));
    if seeds.len() < max_seeds && !seeds_a.is_empty() {
        let take = (max_seeds - seeds.len()).min(seeds_a.len());
        seeds.extend(seeds_a.drain(..take));
    }
    if seeds.len() < max_seeds && !seeds_b.is_empty() {
        let take = (max_seeds - seeds.len()).min(seeds_b.len());
        seeds.extend(seeds_b.drain(..take));
    }
    seeds.sort_by(seed_key);
    seeds
}

#[inline]
fn clamp_center_in_box(s: &mut Square, l_box: f64, pad: f64) {
    let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs()) + pad;
    let lo = r.min(0.5 * l_box);
    let hi = (l_box - r).max(0.5 * l_box);
    s.x = s.x.clamp(lo, hi);
    s.y = s.y.clamp(lo, hi);
}

fn insert_into_voids(base: &[Square], need: usize, l_box: f64, ins_angle: f64) -> Vec<Square> {
    let mut p = Packing {
        n: base.len(),
        squares: base.to_vec(),
    };
    center_packing(&mut p);
    let voids = find_top_voids(&p, l_box, 0.25, (need * 4).max(8));
    let mut added: Vec<(f64, f64)> = Vec::with_capacity(need);
    for &(_dist, vx, vy) in &voids {
        if added.len() >= need {
            break;
        }
        if added.iter().any(|&(ax, ay)| (ax - vx).hypot(ay - vy) < 0.85) {
            continue;
        }
        added.push((vx, vy));
        p.squares.push(Square {
            x: vx,
            y: vy,
            angle: ins_angle,
        });
    }
    while p.squares.len() < base.len() + need {
        p.squares.push(Square {
            x: 0.0,
            y: 0.0,
            angle: ins_angle,
        });
    }
    p.n = p.squares.len();
    p.squares
}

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

/// 3-stage smooth-to-sharp L-BFGS continuation -> localized stress-jitter retries -> zero-inflation SLP.
#[allow(clippy::too_many_arguments)]
fn relax_start_config(
    slp_ctx: &mut HighsCtx,
    lbfgs: &mut Lbfgs,
    start_sq: &[Square],
    n: usize,
    l_sub: f64,
    cur_l: f64,
    clearance: f64,
    seed_u64: u64,
) -> (Option<(Packing, f64, bool)>, f64) {
    let l1 = (l_sub + 0.008).min(cur_l + 0.004);
    let l2 = (l_sub + 0.003).min(cur_l + 0.001);
    let l3 = (l_sub + 0.0005).min(cur_l - 0.0002);

    let stages = [
        (
            l1,
            EnergyParams {
                clearance: 0.0,
                eps_abs: 0.01,
                tau_smin: 0.03,
                wall_weight: 4.0,
                pair_weight: 1.0,
            },
            160usize,
        ),
        (
            l2,
            EnergyParams {
                clearance: 0.0,
                eps_abs: 0.001,
                tau_smin: 0.005,
                wall_weight: 3.0,
                pair_weight: 1.0,
            },
            160usize,
        ),
        (
            l3,
            EnergyParams {
                clearance: 1e-4,
                eps_abs: 1e-5,
                tau_smin: 2e-4,
                wall_weight: 2.5,
                pair_weight: 1.0,
            },
            200usize,
        ),
    ];

    let run_3stage = |lbfgs: &mut Lbfgs, init: &[Square]| -> (Packing, f64) {
        let mut p = Packing {
            n,
            squares: init.to_vec(),
        };
        // Lbfgs::minimize_fixed_l operates inside [0, side_box]^2 (canonicalize), NOT [-L/2, L/2]^2!
        p.canonicalize();
        let mut x = p.to_vec();
        for &(l_box, ref params, iters) in &stages {
            lbfgs.minimize_fixed_l(&mut x, n, l_box, params, iters, 1e-10);
            let mut tmp = Packing::from_vec(n, &x);
            tmp.canonicalize();
            x = tmp.to_vec();
        }
        let mut out = Packing::from_vec(n, &x);
        center_packing(&mut out);
        let ov = max_overlap(&out.squares, 0.0);
        (out, ov)
    };

    let (mut best_p, mut best_ov) = run_3stage(lbfgs, start_sq);

    // Localized stress-jitter retries (up to 2) if residual overlap > 0.004
    if best_ov > 0.004 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed_u64);
        for _retry in 0..2 {
            let mut hot = vec![false; n];
            let half = 0.5 * l3;
            for i in 0..n {
                let a = best_p.squares[i];
                let r = 0.5 * (a.angle.cos().abs() + a.angle.sin().abs());
                let wov = (-(a.x - r + half))
                    .max((a.x + r) - half)
                    .max(-(a.y - r + half))
                    .max((a.y + r) - half);
                if wov > 0.001 {
                    hot[i] = true;
                }
                for j in (i + 1)..n {
                    let b = best_p.squares[j];
                    if (a.x - b.x).abs() < 1.45 && (a.y - b.y).abs() < 1.45 {
                        if sat_overlap_exact(a, b, 1.0) > 0.001 {
                            hot[i] = true;
                            hot[j] = true;
                        }
                    }
                }
            }
            let mut jit_zone = hot.clone();
            for i in 0..n {
                if !hot[i] {
                    continue;
                }
                let a = best_p.squares[i];
                for j in 0..n {
                    if !jit_zone[j] {
                        let b = best_p.squares[j];
                        if (a.x - b.x).hypot(a.y - b.y) <= 2.2 {
                            jit_zone[j] = true;
                        }
                    }
                }
            }
            let mut jit_sq = best_p.squares.clone();
            for i in 0..n {
                if jit_zone[i] {
                    jit_sq[i].x += rng.gen_range(-0.08..0.08);
                    jit_sq[i].y += rng.gen_range(-0.08..0.08);
                    jit_sq[i].angle = normalize_angle(jit_sq[i].angle + rng.gen_range(-0.25..0.25));
                }
            }
            let (cand_p, cand_ov) = run_3stage(lbfgs, &jit_sq);
            if cand_ov < best_ov {
                best_p = cand_p;
                best_ov = cand_ov;
            }
            if best_ov <= 0.004 {
                break;
            }
        }
    }

    // Zero-inflation HiGHS Contact-LP compaction
    let mut best_feas: Option<(Packing, f64)> = None;
    let mut slp_ov = best_ov;
    if let Some(res) = slp_compact_with_ctx(slp_ctx, &best_p, 0.0, 120, 0.025, 1e-11) {
        slp_ov = max_overlap(&res.packing.squares, 0.0);
        if slp_ov <= 0.0 {
            best_feas = Some((res.packing, res.l_side));
        }
    }

    // One gentle fixed-L L-BFGS polish fallback at cur_l - 0.0001 if needed
    let need_fb = match &best_feas {
        Some((_, l)) => *l >= cur_l - 1e-9,
        None => slp_ov < 0.03 || best_ov < 0.03,
    };
    if need_fb {
        let params = EnergyParams {
            clearance: 1e-4,
            eps_abs: 1e-6,
            tau_smin: 1e-4,
            wall_weight: 2.5,
            pair_weight: 1.0,
        };
        let mut can_p = best_p.clone();
        can_p.canonicalize();
        let mut x = can_p.to_vec();
        lbfgs.minimize_fixed_l(&mut x, n, cur_l - 0.0001, &params, 140, 1e-10);
        let mut pol_p = Packing::from_vec(n, &x);
        center_packing(&mut pol_p);
        if let Some(res) = slp_compact_with_ctx(slp_ctx, &pol_p, 0.0, 120, 0.02, 1e-11) {
            if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
                let take = match &best_feas {
                    Some((_, bl)) => res.l_side < *bl,
                    None => true,
                };
                if take {
                    best_feas = Some((res.packing, res.l_side));
                }
            }
        }
    }

    if let Some((p_feas, l_feas)) = best_feas {
        if l_feas < cur_l - 1e-9 {
            if let Some(pol) = slp_polish(&p_feas, clearance) {
                if max_overlap(&pol.packing.squares, 0.0) <= 0.0 && pol.l_side < cur_l - 1e-10 {
                    return (Some((pol.packing, pol.l_side, true)), best_ov);
                }
            }
        }
        return (Some((p_feas, l_feas, false)), best_ov);
    }
    (None, best_ov)
}

fn relax_window_cap_seed(
    slp_ctx: &mut HighsCtx,
    mip_ctx: &mut HighsMipCtx,
    lbfgs: &mut Lbfgs,
    seed: &WindowCapSeed,
    n: usize,
    cur_l: f64,
    clearance: f64,
) -> (Option<(Packing, f64, bool, String)>, usize, f64) {
    let mut configs: Vec<(String, Vec<Square>)> = Vec::with_capacity(5);
    let l_sub = seed.l_sub;

    if !seed.is_expand {
        // 1) keep
        let mut sq_keep = seed.squares.clone();
        for (i, s) in sq_keep.iter_mut().enumerate() {
            if seed.prots[i] > 1e-5 {
                clamp_center_in_box(s, l_sub, 0.005);
            }
        }
        configs.push((format!("{}_keep", seed.tag), sq_keep));

        // 2) flat
        let mut sq_flat = seed.squares.clone();
        for (i, s) in sq_flat.iter_mut().enumerate() {
            if seed.prots[i] > 1e-5 {
                s.angle = 0.0;
                clamp_center_in_box(s, l_sub, 0.002);
            }
        }
        configs.push((format!("{}_flat", seed.tag), sq_flat));

        // 3) half
        let mut sq_half = seed.squares.clone();
        for (i, s) in sq_half.iter_mut().enumerate() {
            if seed.prots[i] > 1e-5 {
                s.angle *= 0.5;
                clamp_center_in_box(s, l_sub, 0.005);
            }
        }
        configs.push((format!("{}_half", seed.tag), sq_half));

        // 4) void-insert (if any protruding)
        if seed.need > 0 {
            let base: Vec<Square> = seed
                .squares
                .iter()
                .enumerate()
                .filter(|&(i, _)| seed.prots[i] <= 1e-5)
                .map(|(_, &s)| s)
                .collect();
            if base.len() < n && n - base.len() <= 8 {
                let sq_void = insert_into_voids(&base, n - base.len(), l_sub, 0.0);
                configs.push((format!("{}_void", seed.tag), sq_void));
            }
        }

        // 5) MILP Edge-Trim (when need >= 1)
        if seed.need >= 1 {
            let mut tilted: Vec<(f64, Square)> = seed
                .squares
                .iter()
                .enumerate()
                .filter(|&(i, s)| s.angle.abs() >= 2.0f64.to_radians() && seed.prots[i] <= 0.25)
                .map(|(i, &s)| (seed.prots[i], s))
                .collect();
            tilted.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            for drop_k in 0..=1usize {
                if tilted.len() <= drop_k {
                    break;
                }
                let t_trim: Vec<Square> = tilted
                    .iter()
                    .take(tilted.len() - drop_k)
                    .map(|x| x.1)
                    .collect();
                let u_milp = milp_upright_refill(mip_ctx, &t_trim, l_sub, 0.018);
                if t_trim.len() + u_milp.len() >= n {
                    let mut comb = u_milp;
                    comb.extend_from_slice(&t_trim);
                    let pruned = if comb.len() > n {
                        prune_to_n(comb, n, l_sub)
                    } else {
                        comb
                    };
                    configs.push((format!("{}_milp{}", seed.tag, drop_k), pruned));
                    break;
                }
            }
        }
    } else {
        // Mode B expand: insert `need` squares into top voids upright & tilted
        if seed.need == 0 {
            configs.push((format!("{}_exp0", seed.tag), seed.squares.clone()));
        } else {
            configs.push((
                format!("{}_exp_up", seed.tag),
                insert_into_voids(&seed.squares, seed.need, l_sub, 0.0),
            ));
            configs.push((
                format!("{}_exp_tilt", seed.tag),
                insert_into_voids(&seed.squares, seed.need, l_sub, 0.40),
            ));
        }
    }

    let mut slp_ok = 0usize;
    let mut min_ov3 = f64::INFINITY;
    let mut best: Option<(Packing, f64, bool, String)> = None;

    for (ci, (cname, sq)) in configs.into_iter().enumerate() {
        let rng_seed = (n as u64) * 1_000_003 + (seed.donor_n as u64) * 7919 + ci as u64 * 97 + 13;
        let (res, ov3) = relax_start_config(slp_ctx, lbfgs, &sq, n, l_sub, cur_l, clearance, rng_seed);
        if ov3 < min_ov3 {
            min_ov3 = ov3;
        }
        if let Some((p, fl, is_win)) = res {
            slp_ok += 1;
            let take = match &best {
                None => true,
                Some((_, bl, bw, _)) => (is_win && !*bw) || (is_win == *bw && fl < *bl),
            };
            if take {
                best = Some((p, fl, is_win, cname));
            }
        }
    }
    (best, slp_ok, min_ov3)
}

#[allow(clippy::too_many_arguments)]
pub fn run_window_cap(
    store_dir: &Path,
    target_ns: &[usize],
    max_need: usize,
    max_seeds: usize,
    threads: usize,
    clearance: f64,
    out_jsonl: &Path,
) -> Result<(), String> {
    let store = load_all_store(store_dir);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon build: {}", e))?;

    for &n in target_ns {
        if n == 0 || n >= store.len() {
            continue;
        }
        let Some((_, cur_l)) = &store[n] else {
            continue;
        };
        let cur_l = *cur_l;
        let t_n = Instant::now();

        let seeds = collect_window_cap_seeds(&store, n, cur_l, max_need, max_seeds);
        let n_seeds = seeds.len();
        let out_mtx = Mutex::new(());

        let results: Vec<(Option<(Packing, f64, bool, String)>, usize, f64)> = pool.install(|| {
            seeds
                .par_iter()
                .map_init(
                    || (HighsCtx::new(), HighsMipCtx::new(0.8), Lbfgs::new(14)),
                    |(slp_ctx, mip_ctx, lbfgs), seed| {
                        let (res, ok, ov3) =
                            relax_window_cap_seed(slp_ctx, mip_ctx, lbfgs, seed, n, cur_l, clearance);
                        if let Some((ref p, _, true, ref tag)) = res {
                            let _g = out_mtx.lock().unwrap();
                            let rec = p.to_candidate_record_verbatim(&format!("wincap_{}", tag));
                            let _ = append_candidate_jsonl(out_jsonl, &rec);
                        }
                        (res, ok, ov3)
                    },
                )
                .collect()
        });

        let mut slp_ok = 0usize;
        let mut wins = 0usize;
        let mut best_l = f64::INFINITY;
        let mut best_tag = String::new();
        let mut min_ov3 = f64::INFINITY;
        for (res, ok, ov3) in results {
            slp_ok += ok;
            if ov3 < min_ov3 {
                min_ov3 = ov3;
            }
            if let Some((_, fl, is_win, tag)) = res {
                if is_win {
                    wins += 1;
                }
                if fl < best_l {
                    best_l = fl;
                    best_tag = tag;
                }
            }
        }
        let best_l_str = if best_l.is_finite() {
            format!("{:.6}", best_l)
        } else {
            "n/a".to_string()
        };
        let delta_str = if best_l.is_finite() {
            format!("{:+.6}", best_l - cur_l)
        } else {
            "n/a".to_string()
        };
        let ov3_str = if min_ov3.is_finite() {
            format!("{:.5}", min_ov3)
        } else {
            "n/a".to_string()
        };
        println!(
            "[wincap] n={:4} cur={:.6} | seeds={:2} slp_ok={:3} wins={} min_ov3={} best_L={} (delta={}) [{}] | {:.1}s",
            n,
            cur_l,
            n_seeds,
            slp_ok,
            wins,
            ov3_str,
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
    fn test_window_cap_seeds_on_580_and_794() {
        let t0 = Instant::now();
        let store = load_all_store(Path::new("../solutions/best"));

        let s327 = collect_window_cap_seeds(&store, 327, 18.583287, 6, 48);
        assert!(
            s327.iter().any(|s| s.donor_n == 580 && s.need <= 1),
            "expected m=580->327 (need<=1), got top {:?}",
            s327.iter().take(5).map(|s| (s.donor_n, s.need, s.sum_prot)).collect::<Vec<_>>()
        );

        let s416 = collect_window_cap_seeds(&store, 416, 20.873978, 6, 48);
        assert!(
            s416.iter().any(|s| s.donor_n == 548 && s.need <= 3 && s.sum_prot < 0.5),
            "expected m=548->416 (need<=3, sum_prot<0.5), got top {:?}",
            s416.iter().take(5).map(|s| (s.donor_n, s.need, s.sum_prot)).collect::<Vec<_>>()
        );

        let s584 = collect_window_cap_seeds(&store, 584, 24.676636, 6, 48);
        assert!(
            s584.iter().any(|s| s.donor_n == 794 && s.need <= 4 && s.sum_prot < 0.8),
            "expected m=794->584 (need<=4, sum_prot<0.8), got top {:?}",
            s584.iter().take(5).map(|s| (s.donor_n, s.need, s.sum_prot)).collect::<Vec<_>>()
        );
        assert!(t0.elapsed().as_secs_f64() < 30.0, "seed collection too slow: {:?}", t0.elapsed());
    }
}
