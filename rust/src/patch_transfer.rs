use crate::closure::load_all_store;
use crate::geom::{max_overlap, measure_side, EnergyParams};
use crate::lbfgs::Lbfgs;
use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use crate::slp::{slp_compact_with_ctx, HighsCtx};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PatchRec {
    pub donor_n: usize,
    pub kind: String,
    pub gain: f64,
    #[allow(dead_code)]
    pub r: f64,
    #[serde(default)]
    pub activity: f64,
    /// `[bx, by, ba, ax, ay, aa]` per tile
    pub tiles: Vec<[f64; 6]>,
}

#[derive(Clone)]
struct MatchCand {
    rank_score: f64,
    err: f64,
    activity: f64,
    sym: usize,
    patch_idx: usize,
    matched_idx: Vec<usize>,
    disp_mode: bool,
}

#[inline]
fn patch_activity_stats(patch: &PatchRec) -> (usize, usize, f64, f64) {
    let mut n_tilt_b = 0usize;
    let mut n_tilt_a = 0usize;
    let mut max_dt = 0.0f64;
    let mut sum_dt = 0.0f64;
    let mut sum_mv = 0.0f64;
    for t in &patch.tiles {
        let ba = t[2];
        let aa = t[5];
        if ba.abs() > 0.05 {
            n_tilt_b += 1;
        }
        if aa.abs() > 0.05 {
            n_tilt_a += 1;
        }
        let dt = (2.0 * (ba - aa)).sin().abs() * 0.5;
        let mv = (t[3] - t[0]).hypot(t[4] - t[1]);
        if dt > max_dt {
            max_dt = dt;
        }
        sum_dt += dt;
        sum_mv += mv;
    }
    let act = if patch.activity > 0.0 {
        patch.activity
    } else {
        sum_dt + 0.25 * sum_mv
    };
    (n_tilt_b, n_tilt_a, max_dt, act)
}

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

fn orient_to_box(p: &Packing, sym: usize) -> (Vec<Square>, f64) {
    let mut z: Vec<Square> = p
        .squares
        .iter()
        .map(|s| {
            let mut x = s.x;
            let mut y = s.y;
            let mut a = normalize_angle(s.angle);
            if sym & 1 != 0 {
                std::mem::swap(&mut x, &mut y);
                a = -a;
            }
            if sym & 2 != 0 {
                x = -x;
                a = -a;
            }
            if sym & 4 != 0 {
                y = -y;
                a = -a;
            }
            Square { x, y, angle: wrap_pi4(a) }
        })
        .collect();
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in &z {
        let (sa, ca) = s.angle.sin_cos();
        let r = 0.5 * (ca.abs() + sa.abs());
        min_x = min_x.min(s.x - r);
        max_x = max_x.max(s.x + r);
        min_y = min_y.min(s.y - r);
        max_y = max_y.max(s.y + r);
    }
    for s in &mut z {
        s.x -= min_x;
        s.y -= min_y;
    }
    let l = (max_x - min_x).max(max_y - min_y);
    (z, l)
}

struct HalfGrid {
    dim: usize,
    cells: Vec<i32>,
}

impl HalfGrid {
    fn build(sq: &[Square], l_box: f64) -> Self {
        let dim = (l_box * 2.0).ceil() as usize + 4;
        let mut cells = vec![-1i32; dim * dim];
        for (i, s) in sq.iter().enumerate() {
            let ix = ((s.x * 2.0).floor() as isize).clamp(0, dim as isize - 1) as usize;
            let iy = ((s.y * 2.0).floor() as isize).clamp(0, dim as isize - 1) as usize;
            if cells[ix * dim + iy] < 0 {
                cells[ix * dim + iy] = i as i32;
            }
        }
        Self { dim, cells }
    }

    #[inline]
    fn find_nearest(&self, sq: &[Square], qx: f64, qy: f64, max_d2: f64, used: &[u32], stamp: u32) -> Option<(usize, f64)> {
        let cx = (qx * 2.0).floor() as isize;
        let cy = (qy * 2.0).floor() as isize;
        let d_lim = self.dim as isize;
        let mut best_i: Option<usize> = None;
        let mut best_d2 = max_d2;
        for dx in -1..=1 {
            let ix = cx + dx;
            if ix < 0 || ix >= d_lim {
                continue;
            }
            let row = ix as usize * self.dim;
            for dy in -1..=1 {
                let iy = cy + dy;
                if iy < 0 || iy >= d_lim {
                    continue;
                }
                let ci = self.cells[row + iy as usize];
                if ci < 0 {
                    continue;
                }
                let idx = ci as usize;
                if used[idx] == stamp {
                    continue;
                }
                let s = sq[idx];
                let d2 = (s.x - qx) * (s.x - qx) + (s.y - qy) * (s.y - qy);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_i = Some(idx);
                }
            }
        }
        best_i.map(|i| (i, best_d2))
    }
}

fn match_patch_at(
    patch: &PatchRec,
    sq: &[Square],
    grid: &HalfGrid,
    dx: f64,
    dy: f64,
    anchor_opt: Option<usize>,
    max_err: f64,
    used: &mut [u32],
    stamp: u32,
    out_idx: &mut Vec<usize>,
) -> Option<f64> {
    let k = patch.tiles.len();
    if k == 0 || k > sq.len() {
        return None;
    }
    let err_budget = max_err * k as f64;
    let max_d2 = 0.48 * 0.48;
    let mut sum_e = 0.0;
    out_idx.clear();

    let start_ti = if let Some(ai) = anchor_opt {
        let t = patch.tiles[0];
        let s = sq[ai];
        let ae = (2.0 * (s.angle - t[2])).sin();
        sum_e += 0.5 * ae * ae;
        if sum_e > err_budget {
            return None;
        }
        used[ai] = stamp;
        out_idx.push(ai);
        1
    } else {
        0
    };

    for t in &patch.tiles[start_ti..] {
        let qx = dx + t[0];
        let qy = dy + t[1];
        let (idx, d2) = grid.find_nearest(sq, qx, qy, max_d2, used, stamp)?;
        let ae = (2.0 * (sq[idx].angle - t[2])).sin();
        sum_e += d2 + 0.5 * ae * ae;
        if sum_e > err_budget {
            return None;
        }
        used[idx] = stamp;
        out_idx.push(idx);
    }

    Some(sum_e / k as f64)
}

pub fn run_patch_transfer(
    library_path: &Path,
    store_dir: &Path,
    n: usize,
    top_k: usize,
    max_match_err: f64,
    threads: usize,
    clearance: f64,
    out_jsonl: &Path,
) -> Result<(), String> {
    let t0 = Instant::now();
    let txt = fs::read_to_string(library_path)
        .map_err(|e| format!("read library {}: {}", library_path.display(), e))?;
    let library: Vec<PatchRec> =
        serde_json::from_str(&txt).map_err(|e| format!("parse library: {}", e))?;
    let store = load_all_store(store_dir);
    let (cur_raw, cur_l) = store
        .get(n)
        .and_then(|o| o.as_ref())
        .ok_or_else(|| format!("n={} not found in store {}", n, store_dir.display()))?;
    let cur_l = *cur_l;

    // Precompute all 8 symmetry orientations and half-unit spatial lookup tables
    let syms: Vec<(Vec<Square>, HalfGrid)> = (0..8)
        .map(|sym| {
            let (z, l) = orient_to_box(cur_raw, sym);
            let g = HalfGrid::build(&z, l);
            (z, g)
        })
        .collect();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon build: {}", e))?;

    // Phase 1: parallel screening across all active-tilted patches x 8 symmetries
    let matches_nested: Vec<Vec<MatchCand>> = pool.install(|| {
        library
            .par_iter()
            .enumerate()
            .filter_map(|(pi, p)| {
                if p.donor_n == n || p.tiles.is_empty() || p.tiles.len() > n {
                    return None;
                }
                let (n_tilt_b, n_tilt_a, max_dt, act) = patch_activity_stats(p);
                if n_tilt_b.max(n_tilt_a) < 2 || (max_dt < 0.06 && n_tilt_a == n_tilt_b) {
                    return None;
                }
                Some((pi, p, act))
            })
            .map_init(
                || (vec![0u32; n], 0u32, Vec::<usize>::with_capacity(128)),
                |(used, stamp, buf), (pi, patch, act)| {
                    let is_local = patch.kind == "local";
                    let mut best: Option<MatchCand> = None;
                    let gain_boost = 1.0 + 60.0 * patch.gain.min(0.01);
                    let act_boost = 0.25 + act.min(4.0);
                    let denom = gain_boost * act_boost;
                    for (sym, (sq, grid)) in syms.iter().enumerate() {
                        if !is_local {
                            *stamp = stamp.wrapping_add(1);
                            if *stamp == 0 {
                                used.fill(0);
                                *stamp = 1;
                            }
                            if let Some(err) = match_patch_at(
                                patch, sq, grid, 0.0, 0.0, None, max_match_err, used, *stamp, buf,
                            ) {
                                let rs = (err + 0.015) / denom;
                                if best.as_ref().map_or(true, |b| rs < b.rank_score) {
                                    best = Some(MatchCand {
                                        rank_score: rs,
                                        err,
                                        activity: act,
                                        sym,
                                        patch_idx: pi,
                                        matched_idx: buf.clone(),
                                        disp_mode: false,
                                    });
                                }
                            }
                        } else {
                            let ba0 = patch.tiles[0][2];
                            let mut sym_best_err = max_match_err;
                            for (ai, s) in sq.iter().enumerate() {
                                let ae = (2.0 * (s.angle - ba0)).sin();
                                if ae * ae >= 0.35 {
                                    continue;
                                }
                                *stamp = stamp.wrapping_add(1);
                                if *stamp == 0 {
                                    used.fill(0);
                                    *stamp = 1;
                                }
                                if let Some(err) = match_patch_at(
                                    patch, sq, grid, s.x, s.y, Some(ai), sym_best_err, used, *stamp, buf,
                                ) {
                                    sym_best_err = err;
                                    let rs = (err + 0.015) / denom;
                                    if best.as_ref().map_or(true, |b| rs < b.rank_score) {
                                        best = Some(MatchCand {
                                            rank_score: rs,
                                            err,
                                            activity: act,
                                            sym,
                                            patch_idx: pi,
                                            matched_idx: buf.clone(),
                                            disp_mode: true,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    best.into_iter().collect()
                },
            )
            .collect()
    });

    let mut all_matches: Vec<MatchCand> = matches_nested.into_iter().flatten().collect();
    let total_matched = all_matches.len();
    all_matches.sort_by(|a, b| a.rank_score.partial_cmp(&b.rank_score).unwrap_or(std::cmp::Ordering::Equal));

    // Partition into corner and local pools with balanced quotas (1/donor+kind on pass 1, up to 2 on fallback)
    let mut corner_pool: Vec<MatchCand> = Vec::new();
    let mut local_pool: Vec<MatchCand> = Vec::new();
    for mc in all_matches {
        if library[mc.patch_idx].kind == "corner" {
            corner_pool.push(mc);
        } else {
            local_pool.push(mc);
        }
    }

    let select_from_pool = |pool: &[MatchCand], quota: usize, cap_map: &mut HashMap<(usize, u8), usize>, k_id: u8| -> Vec<MatchCand> {
        let mut out: Vec<MatchCand> = Vec::new();
        let mut used_pi: Vec<usize> = Vec::new();
        for max_per in [1usize, 2usize] {
            if out.len() >= quota {
                break;
            }
            for (idx, mc) in pool.iter().enumerate() {
                if used_pi.contains(&idx) {
                    continue;
                }
                let p = &library[mc.patch_idx];
                let cnt = cap_map.entry((p.donor_n, k_id)).or_insert(0);
                if *cnt < max_per {
                    *cnt += 1;
                    used_pi.push(idx);
                    out.push(mc.clone());
                    if out.len() >= quota {
                        break;
                    }
                }
            }
        }
        out
    };

    let mut cap_map: HashMap<(usize, u8), usize> = HashMap::new();
    let corner_quota = top_k / 2;
    let local_quota = top_k - corner_quota;
    let mut selected_corner = select_from_pool(&corner_pool, corner_quota, &mut cap_map, 0);
    let mut selected_local = select_from_pool(&local_pool, local_quota, &mut cap_map, 1);

    // Top up any shortfall from the other pool
    if selected_corner.len() + selected_local.len() < top_k {
        let need = top_k - (selected_corner.len() + selected_local.len());
        if selected_corner.len() < corner_quota {
            let extra_local = select_from_pool(&local_pool, selected_local.len() + need, &mut cap_map, 1);
            let have: std::collections::HashSet<usize> = selected_local.iter().map(|m| m.patch_idx).collect();
            for mc in extra_local {
                if !have.contains(&mc.patch_idx) {
                    selected_local.push(mc);
                    if selected_corner.len() + selected_local.len() >= top_k {
                        break;
                    }
                }
            }
        } else {
            let extra_corner = select_from_pool(&corner_pool, selected_corner.len() + need, &mut cap_map, 0);
            let have: std::collections::HashSet<usize> = selected_corner.iter().map(|m| m.patch_idx).collect();
            for mc in extra_corner {
                if !have.contains(&mc.patch_idx) {
                    selected_corner.push(mc);
                    if selected_corner.len() + selected_local.len() >= top_k {
                        break;
                    }
                }
            }
        }
    }

    // Dual-mode corner transfer: clone top 8 corner matches (with err > 0.001) in displacement mode
    let mut extra_corner_disp: Vec<MatchCand> = Vec::new();
    for mc in selected_corner.iter().filter(|m| m.err > 0.001).take(8) {
        let mut c = mc.clone();
        c.disp_mode = true;
        extra_corner_disp.push(c);
    }

    let mut selected: Vec<MatchCand> = Vec::with_capacity(selected_corner.len() + selected_local.len() + extra_corner_disp.len());
    selected.extend(selected_corner);
    selected.extend(selected_local);
    selected.extend(extra_corner_disp);

    let n_try = selected.len();
    if n_try == 0 {
        println!(
            "[patch-tx] n={:4} cur={:.6} matched=0 tried=0 slp_ok=0 best_L=n/a wins=0 | {:.1}s",
            n, cur_l, t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    // Phase 2: apply rewrite + full-box unfrozen f64 L-BFGS -> feasible-inflate -> HiGHS SLP
    let params_soft = EnergyParams {
        clearance: 1e-11,
        eps_abs: 1e-5,
        tau_smin: 5e-3,
        wall_weight: 2.0,
        pair_weight: 1.0,
    };
    let params_mid = EnergyParams {
        clearance: 1e-11,
        eps_abs: 1e-8,
        tau_smin: 4e-4,
        wall_weight: 2.0,
        pair_weight: 1.0,
    };
    let params_sharp = EnergyParams {
        clearance: 1e-11,
        eps_abs: 1e-10,
        tau_smin: 1e-5,
        wall_weight: 2.0,
        pair_weight: 1.0,
    };

    let slp_cnt = AtomicUsize::new(0);
    let lb_l = (n as f64).sqrt();

    let results: Vec<(String, f64, Packing)> = pool.install(|| {
        selected
            .into_par_iter()
            .map_init(
                || (Lbfgs::new(10), HighsCtx::new()),
                |(lbfgs, ctx), mc| {
                    let patch = &library[mc.patch_idx];
                    let mut sq = syms[mc.sym].0.clone();
                    let is_corner = patch.kind == "corner";
                    for (t, &ti) in patch.tiles.iter().zip(mc.matched_idx.iter()) {
                        if is_corner && !mc.disp_mode {
                            sq[ti].angle = normalize_angle(t[5]);
                            let (sa, ca) = sq[ti].angle.sin_cos();
                            let r = 0.5 * (ca.abs() + sa.abs());
                            let hi = (cur_l - r).max(r);
                            sq[ti].x = t[3].clamp(r, hi);
                            sq[ti].y = t[4].clamp(r, hi);
                        } else {
                            sq[ti].x += t[3] - t[0];
                            sq[ti].y += t[4] - t[1];
                            sq[ti].angle = normalize_angle(sq[ti].angle + wrap_pi4(t[5] - t[2]));
                            let (sa, ca) = sq[ti].angle.sin_cos();
                            let r = 0.5 * (ca.abs() + sa.abs());
                            let hi = (cur_l - r).max(r);
                            sq[ti].x = sq[ti].x.clamp(r, hi);
                            sq[ti].y = sq[ti].y.clamp(r, hi);
                        }
                    }

                    let mut p = Packing { n, squares: sq };
                    p.canonicalize();
                    let mut x = p.to_vec();

                    // Stage 1: soft unfrozen full-box unjamming
                    lbfgs.minimize_fixed_l(&mut x, n, cur_l + 0.02, &params_soft, 160, 1e-10);
                    // Stage 2: joint (x, y, theta, L) compaction
                    let mut l_cur = cur_l + 0.02;
                    lbfgs.minimize_joint_l(&mut x, n, &mut l_cur, &params_mid, 0.025, 220);
                    // Stage 3: sharp feasibility polish
                    let p_mid = Packing::from_vec(n, &x);
                    let l_s3 = measure_side(&p_mid).max(lb_l) + 0.002;
                    lbfgs.minimize_fixed_l(&mut x, n, l_s3, &params_sharp, 180, 1e-12);

                    let mut p_rel = Packing::from_vec(n, &x);
                    let mut ov = max_overlap(&p_rel.squares, 0.0);
                    let l_m = measure_side(&p_rel);
                    if ov >= 0.015 || l_m >= cur_l + 0.08 {
                        return None;
                    }

                    // Feasible center inflation so HiGHS Contact-LP starts at exact ov=0.0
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

                    let res = slp_compact_with_ctx(ctx, &p_rel, clearance, 120, 0.020, 1e-11)?;
                    if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
                        slp_cnt.fetch_add(1, Ordering::Relaxed);
                        let mode_s = if is_corner && !mc.disp_mode { "dir" } else { "dsp" };
                        let tag = format!(
                            "donor={}_{}_{}_err={:.4}_act={:.2}",
                            patch.donor_n, patch.kind, mode_s, mc.err, mc.activity
                        );
                        return Some((tag, res.l_side, res.packing));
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
        let rec = pk.to_candidate_record(&format!("ptx_{}", tag));
        append_candidate_jsonl(out_jsonl, &rec)?;
    }

    let n_slp = slp_cnt.load(Ordering::Relaxed);
    if let Some((btag, bl, _)) = sorted.first() {
        println!(
            "[patch-tx] n={:4} cur={:.6} matched={} tried={} slp_ok={} best_L={:.6} (delta={:+.6}) [{}] wins={} | {:.1}s",
            n, cur_l, total_matched, n_try, n_slp, bl, bl - cur_l, btag, winners.len(), t0.elapsed().as_secs_f64()
        );
    } else {
        println!(
            "[patch-tx] n={:4} cur={:.6} matched={} tried={} slp_ok={} best_L=n/a wins=0 | {:.1}s",
            n, cur_l, total_matched, n_try, n_slp, t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_patch_transfer_smoke() {
        let store_dir = Path::new("../solutions/best");
        if !store_dir.exists() {
            return;
        }
        let store = load_all_store(store_dir);
        let (p10, _) = store[10].as_ref().unwrap();
        let (z10, _) = orient_to_box(p10, 0);
        // Synthetic local patch built directly from the first 5 squares of n=10
        let cx = z10[0].x;
        let cy = z10[0].y;
        let tiles: Vec<[f64; 6]> = z10
            .iter()
            .take(5)
            .map(|s| [s.x - cx, s.y - cy, s.angle, s.x - cx, s.y - cy, s.angle + 0.25])
            .collect();
        let lib = vec![PatchRec {
            donor_n: 999,
            kind: "local".to_string(),
            gain: 0.002,
            r: 3.0,
            activity: 1.0,
            tiles,
        }];
        let lib_path = Path::new("/tmp/test_patch_lib.json");
        let out_jsonl = Path::new("/tmp/test_patch_tx.jsonl");
        let _ = fs::remove_file(out_jsonl);
        fs::write(lib_path, serde_json::to_string(&lib).unwrap()).unwrap();
        let res = run_patch_transfer(lib_path, store_dir, 10, 8, 0.14, 4, 1.5e-13, out_jsonl);
        assert!(res.is_ok(), "patch_transfer smoke failed: {:?}", res.err());
        let _ = fs::remove_file(lib_path);
        let _ = fs::remove_file(out_jsonl);
    }
}
