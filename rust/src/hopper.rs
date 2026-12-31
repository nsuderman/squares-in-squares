use crate::dd_sat::center_packing;
use crate::geom::{max_overlap, measure_side, sat_overlap_exact};
use crate::lbfgs::Lbfgs;
use crate::model::{Packing, Square};
use crate::polish::coarse_untangle;
use crate::slp::{slp_compact_with_ctx, HighsCtx};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::f64::consts::FRAC_PI_4;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

#[derive(Clone)]
struct EliteEntry {
    l: f64,
    packing: Packing,
    forces: Vec<f64>,
    fx: f64,
    fy: f64,
}

/// Fast 2D distance-transform void finder inside [-L/2 + 0.5, L/2 - 0.5]^2.
/// Returns top `k` void centers maximizing min distance to existing squares.
pub fn find_top_voids(p: &Packing, l_box: f64, grid_res: f64, k: usize) -> Vec<(f64, f64, f64)> {
    let half = 0.5 * l_box;
    let lo = -half + 0.51;
    let hi = half - 0.51;
    if hi <= lo {
        return vec![(0.0, 0.0, 0.0)];
    }
    let m = (((hi - lo) / grid_res).ceil() as usize).clamp(4, 96);
    let step = (hi - lo) / (m as f64 - 1.0).max(1.0);
    let mut cands: Vec<(f64, f64, f64)> = Vec::with_capacity(m * m);
    for iy in 0..m {
        let py = lo + iy as f64 * step;
        for ix in 0..m {
            let px = lo + ix as f64 * step;
            let mut md2 = f64::INFINITY;
            for s in &p.squares {
                let dx = px - s.x;
                let dy = py - s.y;
                let d2 = dx * dx + dy * dy;
                if d2 < md2 {
                    md2 = d2;
                }
            }
            cands.push((md2.sqrt(), px, py));
        }
    }
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut picked: Vec<(f64, f64, f64)> = Vec::with_capacity(k);
    for (d, x, y) in cands {
        let far_enough = picked.iter().all(|&(_, px, py)| {
            let dx = x - px;
            let dy = y - py;
            dx * dx + dy * dy >= 0.85 * 0.85
        });
        if far_enough {
            picked.push((d, x, y));
            if picked.len() >= k {
                break;
            }
        }
    }
    picked
}

/// Sample a square index proportional to load-bearing force (F_i + 0.005)^1.5.
fn sample_force_square(forces: &[f64], rng: &mut impl Rng) -> usize {
    let n = forces.len();
    if n == 0 {
        return 0;
    }
    let mut total = 0.0f64;
    let mut w = Vec::with_capacity(n);
    for &f in forces {
        let wi = (f.max(0.0) + 0.005).powf(1.5);
        w.push(wi);
        total += wi;
    }
    if total <= 0.0 {
        return rng.gen_range(0..n);
    }
    let mut r = rng.gen_range(0.0..total);
    for (i, &wi) in w.iter().enumerate() {
        r -= wi;
        if r <= 0.0 {
            return i;
        }
    }
    n - 1
}

/// BFS contact cluster starting at `seed` prioritizing active high-force contacts.
fn contact_cluster_force(p: &Packing, forces: &[f64], seed: usize, max_k: usize) -> Vec<usize> {
    let mut visited = vec![false; p.n];
    let mut q = VecDeque::new();
    let mut cluster = Vec::with_capacity(max_k);
    visited[seed] = true;
    q.push_back(seed);
    while let Some(u) = q.pop_front() {
        cluster.push(u);
        if cluster.len() >= max_k {
            break;
        }
        let su = p.squares[u];
        let mut neigh: Vec<(f64, usize)> = Vec::new();
        for v in 0..p.n {
            if visited[v] {
                continue;
            }
            let sv = p.squares[v];
            let dx = sv.x - su.x;
            let dy = sv.y - su.y;
            if dx * dx + dy * dy <= 1.55 * 1.55 && sat_overlap_exact(su, sv, 1.06) > 0.0 {
                neigh.push((forces.get(v).copied().unwrap_or(0.0), v));
            }
        }
        neigh.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (_, v) in neigh {
            if !visited[v] {
                visited[v] = true;
                q.push_back(v);
            }
        }
    }
    cluster
}

/// Apply one force-guided wider-move perturbation (50% standard k<=10, 50% wider k<=24 + room <=0.28).
fn perturb_force_guided(
    entry: &EliteEntry,
    rng: &mut impl Rng,
    move_kind: u8,
) -> (Packing, f64, &'static str) {
    let mut p = entry.packing.clone();
    center_packing(&mut p);
    let l = measure_side(&p);
    let wide = rng.gen_bool(0.5);
    let pin_x = entry.fx >= entry.fy;

    match move_kind {
        // 0: Force-chain buckling cluster (orthogonal to dominant pinning axis)
        0 => {
            let seed = sample_force_square(&entry.forces, rng);
            let max_k = if wide {
                rng.gen_range(10..=24.min(p.n))
            } else {
                rng.gen_range(3..=10.min(p.n))
            };
            let cluster = contact_cluster_force(&p, &entry.forces, seed, max_k);
            let room = if wide { rng.gen_range(0.04..0.28) } else { rng.gen_range(0.005..0.06) };
            let mag = rng.gen_range(0.015..0.11);
            let sx = if pin_x { rng.gen_range(-mag * 0.6..mag * 0.6) } else { rng.gen_range(-mag..mag) };
            let sy = if pin_x { rng.gen_range(-mag..mag) } else { rng.gen_range(-mag * 0.6..mag * 0.6) };
            let d_ang = rng.gen_range(-0.08..0.08);
            let jitter = rng.gen_range(0.002..0.03);
            let cx = p.squares[seed].x;
            let cy = p.squares[seed].y;
            let exp = if wide { 1.0 + rng.gen_range(0.0..0.035) } else { 1.0 };
            for &idx in &cluster {
                let s = &mut p.squares[idx];
                s.x = cx + (s.x - cx) * exp + sx + rng.gen_range(-jitter..jitter);
                s.y = cy + (s.y - cy) * exp + sy + rng.gen_range(-jitter..jitter);
                s.angle += d_ang + rng.gen_range(-0.035..0.035);
            }
            (p, l + room, if wide { "fchain_wide" } else { "fchain" })
        }
        // 1: Force-guided distance-transform void relocation ("room for one more")
        1 => {
            let src = sample_force_square(&entry.forces, rng);
            let res = if l > 20.0 { 0.35 } else { 0.2 };
            let voids = find_top_voids(&p, l, res, 8);
            let (_, vx, vy) = voids[rng.gen_range(0..voids.len())];
            let ang = match rng.gen_range(0..5) {
                0 => 0.0,
                1 => FRAC_PI_4 * 0.5,
                2 => -FRAC_PI_4 * 0.5,
                3 => FRAC_PI_4,
                _ => rng.gen_range(-FRAC_PI_4..FRAC_PI_4),
            };
            p.squares[src] = Square { x: vx, y: vy, angle: ang };
            // Also slightly relax neighbors around the old spot
            let room = if wide { rng.gen_range(0.02..0.18) } else { 0.02 };
            (p, l + room, "void_jump")
        }
        // 2: Anisotropic slack-spending strip/band shear + coherent tilt
        2 => {
            let horiz = if entry.fx > 0.65 {
                true
            } else if entry.fy > 0.65 {
                false
            } else {
                rng.gen_bool(0.5)
            };
            let cut = rng.gen_range(-0.38 * l..0.38 * l);
            let band_w = if wide { rng.gen_range(1.5..4.5) } else { rng.gen_range(0.8..2.6) };
            let shear = rng.gen_range(0.015..0.10) * if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            let tilt = rng.gen_range(-0.045..0.045);
            for s in &mut p.squares {
                let coord = if horiz { s.y } else { s.x };
                if (coord - cut).abs() < band_w {
                    if horiz {
                        s.x += shear;
                    } else {
                        s.y += shear;
                    }
                    if s.angle.abs() > 0.015 || rng.gen_bool(0.35) {
                        s.angle += tilt;
                    }
                }
            }
            let room = if wide { rng.gen_range(0.02..0.16) } else { 0.015 };
            (p, l + room, "aniso_shear")
        }
        // 3: Coherent tilted-component rotation tweak (escapes wrong-angle band basins)
        3 => {
            let sign_target = if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            let d_th = rng.gen_range(0.008..0.055) * if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            let pos_j = rng.gen_range(0.003..0.025);
            let mut moved = 0usize;
            for s in &mut p.squares {
                if s.angle.abs() > 0.05 && s.angle * sign_target > 0.0 {
                    s.angle += d_th;
                    s.x += rng.gen_range(-pos_j..pos_j);
                    s.y += rng.gen_range(-pos_j..pos_j);
                    moved += 1;
                }
            }
            if moved == 0 {
                // Fallback: global expand + angle shake
                let exp = rng.gen_range(1.003..1.018);
                for s in &mut p.squares {
                    s.x *= exp;
                    s.y *= exp;
                    s.angle += rng.gen_range(-0.06..0.06);
                }
            }
            let room = if wide { rng.gen_range(0.03..0.22) } else { 0.02 };
            (p, l + room, "band_tilt")
        }
        // 4: Large-Neighborhood Ruin-and-Recreate (removes high-force cluster, greedily repacks into voids)
        4 => {
            let seed = sample_force_square(&entry.forces, rng);
            let (lo_k, hi_k) = if p.n <= 400 {
                (6usize, 14usize.min(p.n))
            } else {
                (8usize, 18usize.min(p.n))
            };
            let k_ruin = if hi_k <= lo_k { lo_k.min(p.n) } else { rng.gen_range(lo_k..=hi_k) };
            let cluster = contact_cluster_force(&p, &entry.forces, seed, k_ruin);
            let mut removed = vec![false; p.n];
            for &idx in &cluster {
                removed[idx] = true;
            }
            let mut placed: Vec<Square> = p
                .squares
                .iter()
                .enumerate()
                .filter(|(i, _)| !removed[*i])
                .map(|(_, &s)| s)
                .collect();
            let room = rng.gen_range(0.015..0.12);
            let room_l = l + room;
            let res = if l > 20.0 { 0.45 } else { 0.25 };
            let cand_angles = [0.0, 0.42, -0.42, FRAC_PI_4];
            let max_d2 = 1.48 * 1.48;

            for _ in 0..cluster.len() {
                let tmp = Packing {
                    n: placed.len(),
                    squares: placed.clone(),
                };
                let voids = find_top_voids(&tmp, room_l, res, 6);
                let rand_ang = rng.gen_range(-FRAC_PI_4..FRAC_PI_4);
                let mut best_ov = f64::INFINITY;
                let mut best_sq = Square {
                    x: voids[0].1,
                    y: voids[0].2,
                    angle: 0.0,
                };
                for &(_, vx, vy) in &voids {
                    for &ang in cand_angles.iter().chain(std::iter::once(&rand_ang)) {
                        let cand = Square {
                            x: vx,
                            y: vy,
                            angle: ang,
                        };
                        let mut mx_ov = 0.0f64;
                        for &ex in &placed {
                            let dx = ex.x - cand.x;
                            let dy = ex.y - cand.y;
                            if dx * dx + dy * dy >= max_d2 {
                                continue;
                            }
                            let ov = sat_overlap_exact(cand, ex, 1.0);
                            if ov > mx_ov {
                                mx_ov = ov;
                                if mx_ov >= best_ov {
                                    break;
                                }
                            }
                        }
                        if mx_ov < best_ov {
                            best_ov = mx_ov;
                            best_sq = cand;
                        }
                    }
                }
                placed.push(best_sq);
            }
            (
                Packing {
                    n: p.n,
                    squares: placed,
                },
                room_l,
                "ruin_repack",
            )
        }
        // 5: Multi-void jump (relocate 2..=4 high-force squares to distinct top voids)
        5 => {
            let k_jump = rng.gen_range(2..=4usize).min(p.n);
            let mut srcs: Vec<usize> = Vec::with_capacity(k_jump);
            for _ in 0..(k_jump * 4) {
                let s = sample_force_square(&entry.forces, rng);
                if !srcs.contains(&s) {
                    srcs.push(s);
                    if srcs.len() >= k_jump {
                        break;
                    }
                }
            }
            let res = if l > 20.0 { 0.35 } else { 0.22 };
            let voids = find_top_voids(&p, l, res, 8);
            // Dominant tilt angle estimate
            let mut tilts: Vec<f64> = p
                .squares
                .iter()
                .map(|s| s.angle.abs())
                .filter(|&a| a > 0.05)
                .collect();
            let th_band = if tilts.len() >= 4 {
                tilts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                tilts[tilts.len() / 2]
            } else {
                0.42
            };
            let cand_angs = [0.0, th_band, -th_band, FRAC_PI_4, -FRAC_PI_4];
            let mut used = vec![false; voids.len()];
            for &src in &srcs {
                let mut pick = rng.gen_range(0..voids.len());
                for (vi, &u) in used.iter().enumerate() {
                    if !u && rng.gen_bool(0.5) {
                        pick = vi;
                        break;
                    }
                }
                used[pick] = true;
                let (_, vx, vy) = voids[pick];
                let ang = cand_angs[rng.gen_range(0..cand_angs.len())];
                p.squares[src] = Square { x: vx, y: vy, angle: ang };
            }
            let room = rng.gen_range(0.02..0.16);
            (p, l + room, "multi_void_jump")
        }
        // 6: Band-flip (domain-boundary growth/shrink across upright <-> tilted interface)
        _ => {
            let mut tilts: Vec<f64> = p
                .squares
                .iter()
                .map(|s| s.angle.abs())
                .filter(|&a| a > 0.05)
                .collect();
            let th_band = if tilts.len() >= 4 {
                tilts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                tilts[tilts.len() / 2]
            } else {
                0.42
            };
            // Find boundary tilted squares adjacent to upright squares
            let mut boundary: Vec<usize> = Vec::new();
            for i in 0..p.n {
                if p.squares[i].angle.abs() > 0.05 {
                    let si = p.squares[i];
                    let near_up = p.squares.iter().any(|su| {
                        su.angle.abs() <= 0.05
                            && (su.x - si.x).powi(2) + (su.y - si.y).powi(2) <= 2.2 * 2.2
                    });
                    if near_up {
                        boundary.push(i);
                    }
                }
            }
            let seed = if !boundary.is_empty() && rng.gen_bool(0.7) {
                boundary[rng.gen_range(0..boundary.len())]
            } else {
                sample_force_square(&entry.forces, rng)
            };
            let k_cl = rng.gen_range(8..=22usize).min(p.n);
            let cluster = contact_cluster_force(&p, &entry.forces, seed, k_cl);
            let grow_tilt = rng.gen_bool(0.5);
            let target_sign = if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
            let jitter = rng.gen_range(0.008..0.03);
            for &idx in &cluster {
                let s = &mut p.squares[idx];
                if grow_tilt {
                    if s.angle.abs() <= 0.05 {
                        s.angle = target_sign * th_band + rng.gen_range(-0.04..0.04);
                    }
                } else if s.angle.abs() > 0.05 {
                    s.angle = rng.gen_range(-0.02..0.02);
                }
                s.x += rng.gen_range(-jitter..jitter);
                s.y += rng.gen_range(-jitter..jitter);
            }
            let room = rng.gen_range(0.03..0.22);
            (p, l + room, "band_flip")
        }
    }
}

pub struct HopperResult {
    pub best_packing: Packing,
    pub best_l: f64,
    pub improved: bool,
    pub total_runs: u64,
    pub slp_ok: u64,
    pub slp_fail: u64,
    pub chain_accepts: u64,
    pub distinct_basins: u64,
    pub closest_miss_l: f64,
    pub improvements: u64,
    pub best_tag: String,
}

/// Parallel Force-Guided Wider-Move Hopper using two-stage minimization:
/// Fast L-BFGS coarse untangle (only when overlap > 0.015) -> HiGHS SLP Contact-LP compactor.
pub fn run_hopper(
    seeds: Vec<Packing>,
    base_l: f64,
    seconds: f64,
    threads: usize,
    base_seed: u64,
    clearance: f64,
) -> HopperResult {
    let n = seeds[0].n;
    let clr = clearance.max(1.5e-13);

    // Bootstrap elite pool with 1 SLP solve per seed to get exact KKT forces F_i
    let mut init_pool: Vec<EliteEntry> = Vec::with_capacity(seeds.len());
    let mut best_init_l = base_l;
    let mut best_init_p = seeds[0].clone();
    center_packing(&mut best_init_p);
    let mut init_ctx = HighsCtx::new();
    for s in seeds {
        let mut sc = s.clone();
        center_packing(&mut sc);
        if let Some(res) = slp_compact_with_ctx(&mut init_ctx, &sc, clr, 14, 1e-3, 1e-10) {
            if res.l_side < best_init_l - 1e-12 {
                best_init_l = res.l_side;
                best_init_p = res.packing.clone();
            }
            init_pool.push(EliteEntry {
                l: res.l_side,
                packing: res.packing,
                forces: res.forces,
                fx: res.fx,
                fy: res.fy,
            });
        } else {
            init_pool.push(EliteEntry {
                l: measure_side(&sc),
                packing: sc,
                forces: vec![1.0 / (n.max(1) as f64); n],
                fx: 0.5,
                fy: 0.5,
            });
        }
    }
    init_pool.sort_by(|a, b| a.l.partial_cmp(&b.l).unwrap());
    let true_base_l = base_l.min(best_init_l);

    let best_bits = AtomicU64::new(true_base_l.to_bits());
    let total_runs = AtomicU64::new(0);
    let slp_ok = AtomicU64::new(0);
    let slp_fail = AtomicU64::new(0);
    let chain_accepts = AtomicU64::new(0);
    let distinct_basins = AtomicU64::new(0);
    let closest_bits = AtomicU64::new(f64::INFINITY.to_bits());
    let improvements = AtomicU64::new(0);
    let stop = AtomicBool::new(false);
    let improved_vs_arg = best_init_l < base_l - 1e-11;
    let best_state = Mutex::new((
        best_init_p,
        true_base_l,
        if improved_vs_arg { "rust_slp_init".to_string() } else { "initial".to_string() },
        improved_vs_arg,
    ));
    let pool_state: Mutex<Vec<EliteEntry>> = Mutex::new(init_pool);

    let start_time = Instant::now();
    let budget = Duration::from_secs_f64(seconds.max(0.5));
    let n_threads = threads.max(1);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .build()
        .unwrap();

    pool.install(|| {
        (0..n_threads).into_par_iter().for_each(|tid| {
            let mut rng = ChaCha8Rng::seed_from_u64(
                base_seed.wrapping_add((tid as u64 + 1) * 0x9E37_79B9_7F4A_7C15),
            );
            // Geometric Metropolis basin-hopping temperature ladder across threads
            let frac = if n_threads <= 1 {
                0.0
            } else {
                tid as f64 / (n_threads - 1) as f64
            };
            let t_chain = 1.5e-4 * (8.0e-3 / 1.5e-4_f64).powf(frac);

            let mut cur_entry = {
                let guard = pool_state.lock().unwrap();
                guard[tid % guard.len()].clone()
            };
            let mut steps_since_distinct = 0usize;
            let mut steps_far = 0usize;
            let mut lbfgs = Lbfgs::new(10);
            let mut ctx = HighsCtx::new();
            ctx.set_time_limit(if n > 500 { 8.0 } else { 6.0 });

            while !stop.load(Ordering::Relaxed) {
                if start_time.elapsed() >= budget {
                    stop.store(true, Ordering::Relaxed);
                    break;
                }

                let r: f64 = rng.gen();
                let move_kind = if r < 0.22 {
                    0 // fchain
                } else if r < 0.37 {
                    1 // void_jump
                } else if r < 0.51 {
                    2 // aniso_shear
                } else if r < 0.63 {
                    3 // band_tilt
                } else if r < 0.78 {
                    4 // ruin_repack
                } else if r < 0.88 {
                    5 // multi_void_jump
                } else {
                    6 // band_flip
                };

                let (mut pert, room_l, mname) = perturb_force_guided(&cur_entry, &mut rng, move_kind);

                // Stage A: adaptive L-BFGS coarse untangle whenever overlap is non-trivial
                let ov0 = max_overlap(&pert.squares, 0.0);
                if ov0 > 1e-3 {
                    let u_iters = if n <= 150 { 130 } else if n <= 500 { 150 } else { 220 };
                    pert = coarse_untangle(&pert, &mut lbfgs, room_l, u_iters);
                    if max_overlap(&pert.squares, 0.0) > 0.025 {
                        pert = coarse_untangle(&pert, &mut lbfgs, room_l + 0.05, 160);
                    }
                }

                // Stage B: exact HiGHS SLP Contact-LP compaction (extracts KKT forces too!)
                let max_slp = if n <= 150 { 22 } else if n <= 500 { 18 } else { 18 };
                let init_delta = if n > 500 { 0.018 } else { 0.025 };
                total_runs.fetch_add(1, Ordering::Relaxed);
                let Some(res) = slp_compact_with_ctx(&mut ctx, &pert, clr, max_slp, init_delta, 1e-10) else {
                    slp_fail.fetch_add(1, Ordering::Relaxed);
                    steps_since_distinct += 1;
                    continue;
                };
                slp_ok.fetch_add(1, Ordering::Relaxed);
                let res_l = res.l_side;
                loop {
                    let prev_bits = closest_bits.load(Ordering::Relaxed);
                    let prev = f64::from_bits(prev_bits);
                    if res_l >= prev {
                        break;
                    }
                    if closest_bits
                        .compare_exchange_weak(
                            prev_bits,
                            res_l.to_bits(),
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                        )
                        .is_ok()
                    {
                        break;
                    }
                }

                let cur_best = f64::from_bits(best_bits.load(Ordering::Relaxed));
                let mut new_best_hit = false;
                if res_l < cur_best - 1e-11 {
                    // Alternating Hopper <-> SLP Polish: run deep SLP polish on breakthrough!
                    let deep = slp_compact_with_ctx(&mut ctx, &res.packing, clr, 28, 1e-3, 1e-12)
                        .unwrap_or_else(|| crate::slp::SlpResult {
                            packing: res.packing.clone(),
                            l_side: res.l_side,
                            forces: res.forces.clone(),
                            fx: res.fx,
                            fy: res.fy,
                            steps: res.steps,
                        });
                    let mut g = best_state.lock().unwrap();
                    if deep.l_side < g.1 - 1e-11 {
                        let tag = format!("rust_pthopper_{}(s={},T={:.1e})", mname, base_seed + tid as u64, t_chain);
                        eprintln!(
                            "[pt-hopper n={} t={:5.1}s tid={:02} T={:.1e} runs={}] NEW BEST {:.12} (delta={:+.3e}) via {}",
                            n,
                            start_time.elapsed().as_secs_f64(),
                            tid,
                            t_chain,
                            total_runs.load(Ordering::Relaxed),
                            deep.l_side,
                            deep.l_side - g.1,
                            mname
                        );
                        g.0 = deep.packing.clone();
                        g.1 = deep.l_side;
                        g.2 = tag;
                        g.3 = true;
                        best_bits.store(deep.l_side.to_bits(), Ordering::Relaxed);
                        improvements.fetch_add(1, Ordering::Relaxed);
                        new_best_hit = true;

                        let ee = EliteEntry {
                            l: deep.l_side,
                            packing: deep.packing,
                            forces: deep.forces,
                            fx: deep.fx,
                            fy: deep.fy,
                        };
                        cur_entry = ee.clone();
                        steps_since_distinct = 0;
                        steps_far = 0;
                        let mut pg = pool_state.lock().unwrap();
                        pg.push(ee);
                        pg.sort_by(|a, b| a.l.partial_cmp(&b.l).unwrap());
                        if pg.len() > 12 {
                            pg.truncate(12);
                        }
                    }
                }

                if new_best_hit {
                    continue;
                }

                // Multi-step Metropolis Basin-Hopping Acceptance over exact SLP minima
                let dl = res_l - cur_entry.l;
                let is_tie = dl.abs() < 1e-7;
                let is_distinct = dl.abs() > 1e-6;
                let in_band = res_l < true_base_l + 0.045;
                let accept = if !in_band {
                    false
                } else if is_tie {
                    rng.gen_bool(0.15)
                } else if dl <= 0.0 {
                    true
                } else {
                    rng.gen::<f64>() < (-dl / t_chain).exp()
                };

                if accept {
                    chain_accepts.fetch_add(1, Ordering::Relaxed);
                    if is_distinct {
                        distinct_basins.fetch_add(1, Ordering::Relaxed);
                        steps_since_distinct = 0;
                    } else {
                        steps_since_distinct += 1;
                    }
                    let ee = EliteEntry {
                        l: res.l_side,
                        packing: res.packing,
                        forces: res.forces,
                        fx: res.fx,
                        fy: res.fy,
                    };
                    // Share promising distinct low-L basins into the global elite pool
                    if res_l < cur_best + 8e-3 && is_distinct {
                        let mut pg = pool_state.lock().unwrap();
                        let dup = pg.iter().any(|e| (e.l - res_l).abs() < 1e-6);
                        if !dup {
                            if pg.len() < 12 {
                                pg.push(ee.clone());
                                pg.sort_by(|a, b| a.l.partial_cmp(&b.l).unwrap());
                            } else if res_l < pg.last().unwrap().l {
                                pg.pop();
                                pg.push(ee.clone());
                                pg.sort_by(|a, b| a.l.partial_cmp(&b.l).unwrap());
                            }
                        }
                    }
                    cur_entry = ee;
                } else {
                    steps_since_distinct += 1;
                }

                if cur_entry.l > true_base_l + 0.040 {
                    steps_far += 1;
                } else {
                    steps_far = 0;
                }

                // Smart escape / re-anchoring to share discoveries across hot & cold chains
                if steps_since_distinct >= 40 || steps_far >= 25 {
                    let guard = pool_state.lock().unwrap();
                    if rng.gen_bool(0.5) || guard.len() == 1 {
                        cur_entry = guard[0].clone();
                    } else {
                        cur_entry = guard[rng.gen_range(0..guard.len())].clone();
                    }
                    steps_since_distinct = 0;
                    steps_far = 0;
                }
            }
        });
    });

    let (best_packing, best_l, best_tag, did_improve) = best_state.into_inner().unwrap();
    HopperResult {
        best_packing,
        best_l,
        improved: did_improve,
        total_runs: total_runs.load(Ordering::Relaxed),
        slp_ok: slp_ok.load(Ordering::Relaxed),
        slp_fail: slp_fail.load(Ordering::Relaxed),
        chain_accepts: chain_accepts.load(Ordering::Relaxed),
        distinct_basins: distinct_basins.load(Ordering::Relaxed),
        closest_miss_l: f64::from_bits(closest_bits.load(Ordering::Relaxed)),
        improvements: improvements.load(Ordering::Relaxed),
        best_tag,
    }
}
