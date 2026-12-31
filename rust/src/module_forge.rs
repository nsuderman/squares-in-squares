use crate::dd_sat::center_packing;
use crate::geom::{bounding_box, max_overlap, sat_overlap_exact, EnergyParams};
use crate::hopper::find_top_voids;
use crate::lbfgs::Lbfgs;
use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use crate::slp::{measure_wh, slp_compact_with_ctx, slp_polish, slp_rect_compact_with_ctx, HighsCtx};
use rayon::prelude::*;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

const MODF_MAGIC: u32 = 0x4D4F4446;

pub fn load_module_bin(path: &Path) -> Result<(usize, f64, Vec<Packing>), String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut hdr = [0u8; 20];
    f.read_exact(&mut hdr).map_err(|e| format!("read header: {}", e))?;
    let magic = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    if magic != MODF_MAGIC {
        return Err(format!("bad MODF magic: 0x{:08x}", magic));
    }
    let m = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    let count = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
    let h_fixed = f64::from_le_bytes(hdr[12..20].try_into().unwrap());

    let mut raw = vec![0u8; count * m * 3 * 8];
    f.read_exact(&mut raw).map_err(|e| format!("read records: {}", e))?;
    let mut packs = Vec::with_capacity(count);
    let mut off = 0usize;
    for _ in 0..count {
        let mut sq = Vec::with_capacity(m);
        for _ in 0..m {
            let x = f64::from_le_bytes(raw[off..off + 8].try_into().unwrap());
            let y = f64::from_le_bytes(raw[off + 8..off + 16].try_into().unwrap());
            let angle = f64::from_le_bytes(raw[off + 16..off + 24].try_into().unwrap());
            off += 24;
            sq.push(Square {
                x,
                y,
                angle: normalize_angle(angle),
            });
        }
        packs.push(Packing { n: m, squares: sq });
    }
    Ok((m, h_fixed, packs))
}

/// Stack `copies` copies of a module vertically (direct or alternating y-mirrored) and attach
/// a `u_cols x k_rows` upright grid right beside it.
pub fn assemble_stacked_box(
    mod_p: &Packing,
    copies: usize,
    mirror_alt: bool,
    u_cols: usize,
    k_rows: usize,
    top_flush_gap: f64,
) -> Packing {
    let (x0, y0, x1, y1) = bounding_box(&mod_p.squares);
    let w_mod = (x1 - x0).max(0.0);
    let h_mod = (y1 - y0).max(0.0);
    let mut sq = Vec::with_capacity(mod_p.n * copies + u_cols * k_rows);

    for c in 0..copies {
        let flip = mirror_alt && (c % 2 == 1);
        let y_off = c as f64 * h_mod;
        for s in &mod_p.squares {
            let lx = s.x - x0;
            let ly = s.y - y0;
            if flip {
                sq.push(Square {
                    x: lx,
                    y: y_off + (h_mod - ly),
                    angle: normalize_angle(-s.angle),
                });
            } else {
                sq.push(Square {
                    x: lx,
                    y: y_off + ly,
                    angle: normalize_angle(s.angle),
                });
            }
        }
    }

    for col in 0..u_cols {
        let ux = w_mod + 0.5 + col as f64;
        for row in 0..k_rows {
            sq.push(Square {
                x: ux,
                y: 0.5 + row as f64 + top_flush_gap,
                angle: 0.0,
            });
        }
    }
    Packing {
        n: sq.len(),
        squares: sq,
    }
}

fn prune_to_n(mut squares: Vec<Square>, n: usize, l_box: f64) -> Vec<Square> {
    while squares.len() > n {
        let m = squares.len();
        let (min_x, min_y, max_x, max_y) = bounding_box(&squares);
        let cx = 0.5 * (min_x + max_x);
        let cy = 0.5 * (min_y + max_y);
        let half = 0.5 * l_box;
        let mut worst_i = 0usize;
        let mut worst_sc = f64::NEG_INFINITY;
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
            if sc > worst_sc {
                worst_sc = sc;
                worst_i = i;
            }
        }
        squares.swap_remove(worst_i);
    }
    squares
}

#[allow(clippy::too_many_arguments)]
pub fn run_rect_forge_promote(
    in_bin: &Path,
    store_dir: &Path,
    target_n: usize,
    copies: usize,
    u_cols: usize,
    k_rows: usize,
    w_tgt: f64,
    threads: usize,
    clearance: f64,
    skip_rect: bool,
    out_jsonl: &Path,
) -> Result<(), String> {
    let t0 = Instant::now();
    let (m, h_fixed, raw_mods) = load_module_bin(in_bin)?;
    let store_path = store_dir.join(format!("n_{:04}.json", target_n));
    let (_, cur_l) = Packing::load_store_json(&store_path)?;
    let f_cur = (cur_l - (cur_l + 1e-9).floor()).max(0.0);

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon build: {}", e))?;

    if skip_rect {
        let out_mtx = Mutex::new(());
        let box_res: Vec<(Option<(Packing, f64, bool)>, String)> = pool.install(|| {
            raw_mods
                .par_iter()
                .enumerate()
                .map_init(
                    || (HighsCtx::new(), Lbfgs::new(14)),
                    |(slp_ctx, lbfgs), (idx, mod_p)| {
                        let tag = format!("melt_n{}_i{}", target_n, idx);
                        let mut p0 = mod_p.clone();
                        if p0.n != target_n {
                            return (None, tag);
                        }
                        let ov0 = max_overlap(&p0.squares, 0.0);
                        center_packing(&mut p0);
                        let mut best_feas: Option<(Packing, f64)> = None;
                        if let Some(res) =
                            slp_compact_with_ctx(slp_ctx, &p0, 0.0, 120, 0.025, 1e-11)
                        {
                            if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
                                best_feas = Some((res.packing, res.l_side));
                            }
                        }
                        let need_fb = ov0 > 0.003
                            && match &best_feas {
                                Some((_, l)) => *l >= cur_l - 1e-9,
                                None => true,
                            };
                        if need_fb {
                            let params = EnergyParams {
                                clearance: 1e-4,
                                eps_abs: 1e-5,
                                tau_smin: 2e-4,
                                wall_weight: 3.0,
                                pair_weight: 1.0,
                            };
                            for &l_try in &[h_fixed + 0.002, cur_l - 0.0001] {
                                let mut can_p = p0.clone();
                                can_p.canonicalize();
                                let mut x = can_p.to_vec();
                                lbfgs.minimize_fixed_l(&mut x, target_n, l_try, &params, 180, 1e-10);
                                let mut rel = Packing::from_vec(target_n, &x);
                                center_packing(&mut rel);
                                if let Some(res) =
                                    slp_compact_with_ctx(slp_ctx, &rel, 0.0, 120, 0.025, 1e-11)
                                {
                                    if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
                                        let take = match &best_feas {
                                            Some((_, bl)) => res.l_side < *bl,
                                            None => true,
                                        };
                                        if take {
                                            best_feas = Some((res.packing, res.l_side));
                                        }
                                        if res.l_side < cur_l - 1e-9 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if let Some((p_feas, l_feas)) = best_feas {
                            if l_feas < cur_l - 1e-9 {
                                if let Some(pol) = slp_polish(&p_feas, clearance) {
                                    if max_overlap(&pol.packing.squares, 0.0) <= 0.0
                                        && pol.l_side < cur_l - 1e-10
                                    {
                                        let _g = out_mtx.lock().unwrap();
                                        let rec = pol
                                            .packing
                                            .to_candidate_record_verbatim(&format!("softmelt_{}", tag));
                                        let _ = append_candidate_jsonl(out_jsonl, &rec);
                                        return (Some((pol.packing, pol.l_side, true)), tag);
                                    }
                                }
                            }
                            return (Some((p_feas, l_feas, false)), tag);
                        }
                        (None, tag)
                    },
                )
                .collect()
        });

        let mut box_ok = 0usize;
        let mut wins = 0usize;
        let mut best_box_l = f64::INFINITY;
        let mut best_tag = String::new();
        for (opt, tag) in box_res {
            if let Some((_, fl, is_win)) = opt {
                box_ok += 1;
                if is_win {
                    wins += 1;
                }
                if fl < best_box_l {
                    best_box_l = fl;
                    best_tag = tag;
                }
            }
        }
        let bl_str = if best_box_l.is_finite() {
            format!("{:.6}", best_box_l)
        } else {
            "n/a".to_string()
        };
        let d_str = if best_box_l.is_finite() {
            format!("{:+.6}", best_box_l - cur_l)
        } else {
            "n/a".to_string()
        };
        println!(
            "[melt-promote] n={:4} cur={:.6} in={} | box_ok={:2}/{} wins={} best_box_L={} (delta={}) [{}] | {:.1}s",
            target_n,
            cur_l,
            raw_mods.len(),
            box_ok,
            raw_mods.len(),
            wins,
            bl_str,
            d_str,
            best_tag,
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    // Stage 1: Parallel exact rectangular Contact-LP compaction on all kept GPU modules
    let rect_res: Vec<(Packing, f64, f64, f64, bool)> = pool.install(|| {
        raw_mods
            .par_iter()
            .map_init(
                HighsCtx::new,
                |slp_ctx, mod_p| {
                    if let Some((p, w, h)) = slp_rect_compact_with_ctx(
                        slp_ctx,
                        mod_p,
                        h_fixed,
                        0.0,
                        120,
                        0.025,
                        1e-11,
                    ) {
                        let ov = max_overlap(&p.squares, 0.0);
                        (p, w, h, ov, ov <= 0.0 && h <= h_fixed + 1e-6)
                    } else {
                        let (w, h) = measure_wh(mod_p);
                        let ov = max_overlap(&mod_p.squares, 0.0);
                        (mod_p.clone(), w, h, ov, false)
                    }
                },
            )
            .collect()
    });

    let rect_ok = rect_res.iter().filter(|x| x.4).count();
    let mut sorted_mods = rect_res;
    sorted_mods.sort_by(|a, b| {
        b.4.cmp(&a.4)
            .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal))
    });
    let best_rect_w = sorted_mods.iter().find(|x| x.4).map(|x| x.1).unwrap_or(f64::INFINITY);
    let best_rect_h = sorted_mods.iter().find(|x| x.4).map(|x| x.2).unwrap_or(h_fixed);
    let best_dens = if best_rect_w.is_finite() {
        (m as f64) / (best_rect_w * best_rect_h)
    } else {
        0.0
    };

    // Stage 2: Stack top 16 modules (direct & y-mirrored, flush bottom & flush top) + compact full box
    let top_n = sorted_mods.len().min(16);
    let mut stack_jobs: Vec<(usize, bool, f64)> = Vec::with_capacity(top_n * 4);
    for idx in 0..top_n {
        for &mirror in &[false, true] {
            if copies == 1 && mirror {
                continue;
            }
            stack_jobs.push((idx, mirror, 0.0));
            if f_cur > 1e-4 {
                stack_jobs.push((idx, mirror, f_cur));
            }
        }
    }

    let out_mtx = Mutex::new(());
    let box_res: Vec<(Option<(Packing, f64, bool)>, String)> = pool.install(|| {
        stack_jobs
            .par_iter()
            .map_init(
                HighsCtx::new,
                |slp_ctx, &(idx, mirror, fg)| {
                    let mod_p = &sorted_mods[idx].0;
                    let mut box_p = assemble_stacked_box(mod_p, copies, mirror, u_cols, k_rows, fg);
                    if box_p.n + 1 < target_n {
                        return (None, String::new());
                    }
                    if box_p.n == target_n - 1 {
                        center_packing(&mut box_p);
                        let voids = find_top_voids(&box_p, cur_l, 0.25, 1);
                        let (_d, vx, vy) = voids.first().copied().unwrap_or((0.0, 0.0, 0.0));
                        box_p.squares.push(Square {
                            x: vx,
                            y: vy,
                            angle: 0.0,
                        });
                        box_p.n += 1;
                    } else if box_p.n > target_n {
                        box_p.squares = prune_to_n(box_p.squares, target_n, cur_l);
                        box_p.n = target_n;
                    }
                    center_packing(&mut box_p);
                    let tag = format!(
                        "m{}_c{}_{}_f{:.2}_i{}",
                        m,
                        copies,
                        if mirror { "mir" } else { "dir" },
                        fg,
                        idx
                    );
                    if let Some(res) = slp_compact_with_ctx(slp_ctx, &box_p, 0.0, 120, 0.025, 1e-11) {
                        if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
                            if res.l_side < cur_l - 1e-9 {
                                if let Some(pol) = slp_polish(&res.packing, clearance) {
                                    if max_overlap(&pol.packing.squares, 0.0) <= 0.0
                                        && pol.l_side < cur_l - 1e-10
                                    {
                                        let _g = out_mtx.lock().unwrap();
                                        let rec = pol
                                            .packing
                                            .to_candidate_record_verbatim(&format!("modforge_{}", tag));
                                        let _ = append_candidate_jsonl(out_jsonl, &rec);
                                        return (Some((pol.packing, pol.l_side, true)), tag);
                                    }
                                }
                            }
                            return (Some((res.packing, res.l_side, false)), tag);
                        }
                    }
                    (None, tag)
                },
            )
            .collect()
    });

    let mut box_ok = 0usize;
    let mut wins = 0usize;
    let mut best_box_l = f64::INFINITY;
    let mut best_tag = String::new();
    for (opt, tag) in box_res {
        if let Some((_, fl, is_win)) = opt {
            box_ok += 1;
            if is_win {
                wins += 1;
            }
            if fl < best_box_l {
                best_box_l = fl;
                best_tag = tag;
            }
        }
    }

    let rw_str = if best_rect_w.is_finite() {
        format!("{:.6}", best_rect_w)
    } else {
        "n/a".to_string()
    };
    let bl_str = if best_box_l.is_finite() {
        format!("{:.6}", best_box_l)
    } else {
        "n/a".to_string()
    };
    let d_str = if best_box_l.is_finite() {
        format!("{:+.6}", best_box_l - cur_l)
    } else {
        "n/a".to_string()
    };
    println!(
        "[mod-promote] n={:4} cur={:.6} m={:3} c={} | rect_ok={:2}/{} best_rect_W={} (tgt={:.4}, dW={:+.4}, dens={:.4}) | box_ok={:2} wins={} best_box_L={} (delta={}) [{}] | {:.1}s",
        target_n,
        cur_l,
        m,
        copies,
        rect_ok,
        sorted_mods.len(),
        rw_str,
        w_tgt,
        if best_rect_w.is_finite() { best_rect_w - w_tgt } else { 99.0 },
        best_dens,
        box_ok,
        wins,
        bl_str,
        d_str,
        best_tag,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_module_forge_stack_assembly() {
        let mut sq = Vec::new();
        for c in 0..3 {
            for r in 0..3 {
                sq.push(Square {
                    x: c as f64 + 0.5,
                    y: r as f64 + 0.5,
                    angle: 0.0,
                });
            }
        }
        let mod_p = Packing { n: 9, squares: sq };
        let full = assemble_stacked_box(&mod_p, 2, true, 3, 6, 0.0);
        assert_eq!(full.n, 36);
        assert!(max_overlap(&full.squares, 0.0) <= 1e-12);
        let (w, h) = measure_wh(&full);
        assert!((w - 6.0).abs() < 1e-9 && (h - 6.0).abs() < 1e-9);
    }
}
