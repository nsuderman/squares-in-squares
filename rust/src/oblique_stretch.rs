use crate::band_seeds::bipartite_mis;
use crate::closure::load_all_store;
use crate::dd_sat::center_packing;
use crate::geom::{bounding_box, max_overlap, sat_overlap_exact, EnergyParams};
use crate::graft_milp::{milp_upright_refill, HighsMipCtx};
use crate::lbfgs::Lbfgs;
use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use crate::slp::{slp_compact_with_ctx, slp_polish, HighsCtx};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

#[inline]
fn ang_deg(rad: f64) -> f64 {
    normalize_angle(rad).to_degrees()
}

/// Split a normalized `[0, L]^2` packing's tilted squares (`|angle| >= 2°`) into spatial connected components.
pub fn extract_tilted_components(p: &Packing) -> Vec<Vec<Square>> {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    let mut d45 = Vec::new();
    for &s in &p.squares {
        let a = normalize_angle(s.angle);
        let deg = a.to_degrees();
        let sq = Square {
            x: s.x,
            y: s.y,
            angle: a,
        };
        if deg.abs() < 2.0 {
            continue;
        } else if deg.abs() > 40.0 {
            d45.push(sq);
        } else if deg > 0.0 {
            pos.push(sq);
        } else {
            neg.push(sq);
        }
    }

    let mut comps = Vec::new();
    for bucket in [pos, neg, d45] {
        if bucket.len() < 12 {
            continue;
        }
        let m = bucket.len();
        let mut vis = vec![false; m];
        let mut q = VecDeque::new();
        for start in 0..m {
            if vis[start] {
                continue;
            }
            vis[start] = true;
            q.clear();
            q.push_back(start);
            let mut comp = Vec::new();
            while let Some(u) = q.pop_front() {
                comp.push(bucket[u]);
                let su = bucket[u];
                for v in 0..m {
                    if !vis[v] {
                        let dx = bucket[v].x - su.x;
                        let dy = bucket[v].y - su.y;
                        if dx * dx + dy * dy <= 2.2 * 2.2 {
                            vis[v] = true;
                            q.push_back(v);
                        }
                    }
                }
            }
            if comp.len() >= 12 {
                comps.push(comp);
            }
        }
    }
    comps.sort_by(|a, b| b.len().cmp(&a.len()));
    comps
}

/// Auto-detect top 2D integer translation period vectors `(dx, dy)` in `[-8..=8]^2 \ {(0,0)}`.
pub fn detect_periods(comp: &[Square], max_keep: usize) -> Vec<(i32, i32)> {
    let n = comp.len();
    if n < 12 {
        return Vec::new();
    }
    let cell = 1.0f64;
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(n);
    for (i, s) in comp.iter().enumerate() {
        grid.entry(((s.x / cell).floor() as i32, (s.y / cell).floor() as i32))
            .or_default()
            .push(i);
    }

    let min_hits = 8usize.max((0.26 * n as f64) as usize);
    let tol = 0.14f64;
    let tol2 = tol * tol;
    let mut found: Vec<(f64, usize, i32, i32)> = Vec::new();

    for dx in 0..=8i32 {
        let dy_lo = if dx == 0 { 1 } else { -8 };
        for dy in dy_lo..=8i32 {
            let mut hits = 0usize;
            let mut err_sum = 0.0f64;
            for s in comp {
                let tx = s.x + dx as f64;
                let ty = s.y + dy as f64;
                let gx = (tx / cell).floor() as i32;
                let gy = (ty / cell).floor() as i32;
                let mut best_d2 = tol2;
                let mut matched = false;
                for ox in -1..=1 {
                    for oy in -1..=1 {
                        if let Some(bkt) = grid.get(&(gx + ox, gy + oy)) {
                            for &j in bkt {
                                let t = comp[j];
                                let ex = tx - t.x;
                                let ey = ty - t.y;
                                let d2 = ex * ex + ey * ey;
                                if d2 < best_d2 {
                                    best_d2 = d2;
                                    matched = true;
                                }
                            }
                        }
                    }
                }
                if matched {
                    hits += 1;
                    err_sum += best_d2.sqrt();
                }
            }
            if hits >= min_hits {
                found.push((err_sum / hits as f64, hits, dx, dy));
            }
        }
    }

    found.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
    });
    // Also include lowest mean-error vectors if not already in top set
    let mut by_err = found.clone();
    by_err.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.1.cmp(&a.1))
    });

    let mut out = Vec::with_capacity(max_keep);
    for item in found.iter().take((max_keep + 1) / 2).chain(by_err.iter()) {
        let v = (item.2, item.3);
        if !out.contains(&v) {
            out.push(v);
            if out.len() >= max_keep {
                break;
            }
        }
    }
    out
}

#[derive(Clone)]
pub struct SpliceVariant {
    pub squares: Vec<Square>,
    pub ov_int: f64,
    pub label: String,
}

#[inline]
fn fast_max_ov_slice(squares: &[Square]) -> f64 {
    let n = squares.len();
    if n <= 1 {
        return 0.0;
    }
    if n <= 90 {
        let mut mx = 0.0f64;
        for i in 0..n {
            let a = squares[i];
            for j in (i + 1)..n {
                let b = squares[j];
                if (a.x - b.x).abs() < 1.45 && (a.y - b.y).abs() < 1.45 {
                    let ov = sat_overlap_exact(a, b, 1.0);
                    if ov > mx {
                        mx = ov;
                    }
                }
            }
        }
        return mx;
    }
    max_overlap(squares, 0.0)
}

/// Resolve overlaps between two square sets `a` and `b` via exact Hopcroft-Karp Bipartite MIS.
fn mis_merge_two(a: &[Square], b: &[Square], side_check: f64) -> Vec<Square> {
    if a.is_empty() {
        return b.to_vec();
    }
    if b.is_empty() {
        return a.to_vec();
    }
    let cell = 1.5f64;
    let mut b_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(b.len());
    for (bi, sq) in b.iter().enumerate() {
        b_grid
            .entry(((sq.x / cell).floor() as i32, (sq.y / cell).floor() as i32))
            .or_default()
            .push(bi);
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); a.len()];
    let mut has_edge = false;
    for (ai, &sa) in a.iter().enumerate() {
        let gx = (sa.x / cell).floor() as i32;
        let gy = (sa.y / cell).floor() as i32;
        for ox in -1..=1 {
            for oy in -1..=1 {
                if let Some(bkt) = b_grid.get(&(gx + ox, gy + oy)) {
                    for &bi in bkt {
                        let sb = b[bi];
                        if (sa.x - sb.x).abs() < 1.45 && (sa.y - sb.y).abs() < 1.45 {
                            if sat_overlap_exact(sa, sb, side_check) > 0.0 {
                                adj[ai].push(bi);
                                has_edge = true;
                            }
                        }
                    }
                }
            }
        }
    }
    if !has_edge {
        let mut out = Vec::with_capacity(a.len() + b.len());
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        return out;
    }
    let (ka, kb) = bipartite_mis(a.len(), b.len(), &adj);
    let mut out = Vec::with_capacity(ka.len() + kb.len());
    for ai in ka {
        out.push(a[ai]);
    }
    for bi in kb {
        out.push(b[bi]);
    }
    out
}

/// Fast cross-overlap between two square sets.
fn cross_max_ov(a: &[Square], b: &[Square]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let cell = 1.5f64;
    let mut b_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(b.len());
    for (bi, sq) in b.iter().enumerate() {
        b_grid
            .entry(((sq.x / cell).floor() as i32, (sq.y / cell).floor() as i32))
            .or_default()
            .push(bi);
    }
    let mut mx = 0.0f64;
    for &sa in a {
        let gx = (sa.x / cell).floor() as i32;
        let gy = (sa.y / cell).floor() as i32;
        for ox in -1..=1 {
            for oy in -1..=1 {
                if let Some(bkt) = b_grid.get(&(gx + ox, gy + oy)) {
                    for &bi in bkt {
                        let sb = b[bi];
                        if (sa.x - sb.x).abs() < 1.45 && (sa.y - sb.y).abs() < 1.45 {
                            let ov = sat_overlap_exact(sa, sb, 1.0);
                            if ov > mx {
                                mx = ov;
                            }
                        }
                    }
                }
            }
        }
    }
    mx
}

/// Exact lane-normal 2D period splicer for a single tilted component.
/// Returns up to 3 distinct variants: best clean (`ov <= 0.005`), best dense (`ov <= 0.065`),
/// and MIS-repaired (when `0.005 < ov <= 0.25`).
pub fn lane_splice_component(
    comp: &[Square],
    dx: i32,
    dy: i32,
    mult: i32,
) -> Vec<SpliceVariant> {
    if mult == 0 {
        let ov = fast_max_ov_slice(comp);
        return vec![SpliceVariant {
            squares: comp.to_vec(),
            ov_int: ov,
            label: "m0".to_string(),
        }];
    }
    let n = comp.len();
    if n < 12 {
        return Vec::new();
    }
    let mean_deg: f64 = comp.iter().map(|s| ang_deg(s.angle)).sum::<f64>() / (n as f64);
    let th = mean_deg.to_radians();
    let (sa, ca) = th.sin_cos();
    let pnorm = ((dx * dx + dy * dy) as f64).sqrt();
    let normals = [(-sa, ca), (ca, sa), (dx as f64 / pnorm, dy as f64 / pnorm)];

    let mut best_clean: Option<(usize, f64, Vec<Square>)> = None;
    let mut best_dense: Option<(usize, f64, Vec<Square>)> = None;
    let mut best_mis_seed: Option<(usize, f64, Vec<Square>, Vec<Square>)> = None;

    let mut projs = Vec::with_capacity(n);
    let mut lo_part = Vec::with_capacity(n);
    let mut hi_part = Vec::with_capacity(n + 32);

    for &(mut nx, mut ny) in &normals {
        let mut dv = dx as f64 * nx + dy as f64 * ny;
        if dv.abs() < 0.70 {
            continue;
        }
        if dv < 0.0 {
            nx = -nx;
            ny = -ny;
            dv = -dv;
        }
        projs.clear();
        let mut v_min = f64::INFINITY;
        let mut v_max = f64::NEG_INFINITY;
        for s in comp {
            let v = s.x * nx + s.y * ny;
            projs.push(v);
            if v < v_min {
                v_min = v;
            }
            if v > v_max {
                v_max = v;
            }
        }
        let span = v_max - v_min;
        if span <= dv + 0.5 {
            continue;
        }

        for ki in 0..25usize {
            let frac = 0.10 + 0.80 * (ki as f64 / 24.0);
            let v0 = v_min + span * frac;
            lo_part.clear();
            hi_part.clear();

            if mult < 0 {
                let m = (-mult) as f64;
                let cut_hi = v0 + m * dv;
                let sx = -m * dx as f64;
                let sy = -m * dy as f64;
                for (i, &s) in comp.iter().enumerate() {
                    let v = projs[i];
                    if v < v0 {
                        lo_part.push(s);
                    } else if v >= cut_hi {
                        hi_part.push(Square {
                            x: s.x + sx,
                            y: s.y + sy,
                            angle: s.angle,
                        });
                    }
                }
            } else {
                let m = mult as usize;
                let cut_hi = v0 + dv;
                for (i, &s) in comp.iter().enumerate() {
                    let v = projs[i];
                    if v < cut_hi {
                        lo_part.push(s);
                    }
                    if v >= v0 && v < cut_hi {
                        for r in 1..=m {
                            hi_part.push(Square {
                                x: s.x + (r as i32 * dx) as f64,
                                y: s.y + (r as i32 * dy) as f64,
                                angle: s.angle,
                            });
                        }
                    } else if v >= cut_hi {
                        hi_part.push(Square {
                            x: s.x + (m as i32 * dx) as f64,
                            y: s.y + (m as i32 * dy) as f64,
                            angle: s.angle,
                        });
                    }
                }
            }

            let tot = lo_part.len() + hi_part.len();
            if tot < 10 {
                continue;
            }
            let cross = cross_max_ov(&lo_part, &hi_part);
            if cross <= 0.005 {
                let take = match &best_clean {
                    None => true,
                    Some((bc, bo, _)) => tot > *bc || (tot == *bc && cross < *bo),
                };
                if take {
                    let mut merged = Vec::with_capacity(tot);
                    merged.extend_from_slice(&lo_part);
                    merged.extend_from_slice(&hi_part);
                    best_clean = Some((tot, cross, merged));
                }
            }
            if cross <= 0.065 {
                let take = match &best_dense {
                    None => true,
                    Some((bc, bo, _)) => tot > *bc || (tot == *bc && cross < *bo),
                };
                if take {
                    let mut merged = Vec::with_capacity(tot);
                    merged.extend_from_slice(&lo_part);
                    merged.extend_from_slice(&hi_part);
                    best_dense = Some((tot, cross, merged));
                }
            }
            if cross > 0.005 && cross <= 0.25 {
                let take = match &best_mis_seed {
                    None => true,
                    Some((bc, bo, _, _)) => tot > *bc || (tot == *bc && cross < *bo),
                };
                if take {
                    best_mis_seed = Some((tot, cross, lo_part.clone(), hi_part.clone()));
                }
            }
        }
    }

    let mut out = Vec::with_capacity(3);
    let mut clean_cnt = 0usize;
    if let Some((cnt, ov, sq)) = best_clean {
        clean_cnt = cnt;
        out.push(SpliceVariant {
            squares: sq,
            ov_int: ov,
            label: format!("p{}_{}_m{:+}_c", dx, dy, mult),
        });
    }
    if let Some((cnt, ov, sq)) = best_dense {
        if cnt > clean_cnt || out.is_empty() {
            out.push(SpliceVariant {
                squares: sq,
                ov_int: ov,
                label: format!("p{}_{}_m{:+}_d", dx, dy, mult),
            });
        }
    }
    if let Some((_, _, la, hb)) = best_mis_seed {
        let repaired = mis_merge_two(&la, &hb, 0.998);
        if repaired.len() >= 10 && repaired.len() > clean_cnt {
            let rov = fast_max_ov_slice(&repaired);
            out.push(SpliceVariant {
                squares: repaired,
                ov_int: rov,
                label: format!("p{}_{}_m{:+}_mis", dx, dy, mult),
            });
        }
    }
    out
}

#[derive(Clone)]
struct Gadget {
    squares: Vec<Square>,
    donor_n: usize,
    f_donor: f64,
    w: f64,
    h: f64,
    x0: f64,
    y0: f64,
    ov_int: f64,
    is_two_arm: bool,
    tag: String,
}

fn make_gadget(
    squares: Vec<Square>,
    donor_n: usize,
    f_donor: f64,
    ov_int: f64,
    is_two_arm: bool,
    tag: String,
) -> Option<Gadget> {
    if squares.len() < 12 {
        return None;
    }
    let (x0, y0, x1, y1) = bounding_box(&squares);
    let w = x1 - x0;
    let h = y1 - y0;
    if !w.is_finite() || !h.is_finite() || w < 1.0 || h < 1.0 {
        return None;
    }
    Some(Gadget {
        squares,
        donor_n,
        f_donor,
        w,
        h,
        x0,
        y0,
        ov_int,
        is_two_arm,
        tag,
    })
}

fn build_gadget_library(store: &[Option<(Packing, f64)>], pool: &rayon::ThreadPool) -> Vec<Gadget> {
    let t0 = Instant::now();
    let per_donor: Vec<(bool, Vec<Gadget>)> = pool.install(|| {
        (1..store.len())
            .into_par_iter()
            .map(|m| {
                let Some((p_raw, l_m)) = &store[m] else {
                    return (false, Vec::new());
                };
                let mut p = p_raw.clone();
                p.canonicalize();
                let f_donor = (*l_m - (*l_m + 1e-9).floor()).max(0.0);
                let comps = extract_tilted_components(&p);
                if comps.is_empty() {
                    return (false, Vec::new());
                }

                let mut gs = Vec::new();
                if comps.len() == 1 {
                    let c = &comps[0];
                    let periods = detect_periods(c, 5);
                    if let Some(g) = make_gadget(c.clone(), m, f_donor, fast_max_ov_slice(c), false, format!("d{}_raw", m)) {
                        gs.push(g);
                    }
                    for &(dx, dy) in &periods {
                        for &mult in &[-3, -2, -1, 1, 2, 3] {
                            for v in lane_splice_component(c, dx, dy, mult) {
                                if let Some(g) = make_gadget(
                                    v.squares,
                                    m,
                                    f_donor,
                                    v.ov_int,
                                    false,
                                    format!("d{}_{}", m, v.label),
                                ) {
                                    gs.push(g);
                                }
                            }
                        }
                    }
                } else {
                    // 2+ component donor: take top 2 arms for simultaneous 2-arm splices AND standalone 1-arm gadgets
                    let c0 = &comps[0];
                    let c1 = &comps[1];
                    let p0s = detect_periods(c0, 3);
                    let p1s = detect_periods(c1, 3);

                    // Emit full raw tilted set
                    let mut raw_all = Vec::with_capacity(c0.len() + c1.len());
                    raw_all.extend_from_slice(c0);
                    raw_all.extend_from_slice(c1);
                    if let Some(g) = make_gadget(
                        raw_all,
                        m,
                        f_donor,
                        0.0,
                        true,
                        format!("d{}_2raw", m),
                    ) {
                        gs.push(g);
                    }

                    let mut arm0_vars: Vec<SpliceVariant> = vec![SpliceVariant {
                        squares: c0.clone(),
                        ov_int: 0.0,
                        label: "m0".to_string(),
                    }];
                    for &(dx, dy) in p0s.iter().take(2) {
                        for &mult in &[-2, -1, 1, 2] {
                            let mut vars = lane_splice_component(c0, dx, dy, mult);
                            if vars.len() > 2 {
                                vars.truncate(2);
                            }
                            arm0_vars.extend(vars);
                        }
                    }
                    let mut arm1_vars: Vec<SpliceVariant> = vec![SpliceVariant {
                        squares: c1.clone(),
                        ov_int: 0.0,
                        label: "m0".to_string(),
                    }];
                    for &(dx, dy) in p1s.iter().take(2) {
                        for &mult in &[-2, -1, 1, 2] {
                            let mut vars = lane_splice_component(c1, dx, dy, mult);
                            if vars.len() > 2 {
                                vars.truncate(2);
                            }
                            arm1_vars.extend(vars);
                        }
                    }

                    // Standalone arms
                    for v in &arm0_vars {
                        if let Some(g) = make_gadget(
                            v.squares.clone(),
                            m,
                            f_donor,
                            v.ov_int,
                            false,
                            format!("d{}_a0_{}", m, v.label),
                        ) {
                            gs.push(g);
                        }
                    }
                    for v in &arm1_vars {
                        if let Some(g) = make_gadget(
                            v.squares.clone(),
                            m,
                            f_donor,
                            v.ov_int,
                            false,
                            format!("d{}_a1_{}", m, v.label),
                        ) {
                            gs.push(g);
                        }
                    }

                    // Simultaneous 2-arm combinations (deduplicated within donor, skipping (0,0))
                    let mut seen_local: HashSet<(usize, i32, i32)> = HashSet::new();
                    for (i0, v0) in arm0_vars.iter().enumerate() {
                        for (i1, v1) in arm1_vars.iter().enumerate() {
                            if i0 == 0 && i1 == 0 {
                                continue;
                            }
                            let cross = cross_max_ov(&v0.squares, &v1.squares);
                            let (sq, ov_comb, rep_tag) = if cross <= 0.07 {
                                let mut comb = Vec::with_capacity(v0.squares.len() + v1.squares.len());
                                comb.extend_from_slice(&v0.squares);
                                comb.extend_from_slice(&v1.squares);
                                (comb, v0.ov_int.max(v1.ov_int).max(cross), "")
                            } else if cross <= 0.35 {
                                let rep = mis_merge_two(&v0.squares, &v1.squares, 0.996);
                                (rep, v0.ov_int.max(v1.ov_int), "_xm")
                            } else {
                                continue;
                            };
                            if let Some(g) = make_gadget(
                                sq,
                                m,
                                f_donor,
                                ov_comb,
                                true,
                                format!("d{}_2_{}_{}{}", m, v0.label, v1.label, rep_tag),
                            ) {
                                let key = (
                                    g.squares.len(),
                                    (g.w * 20.0).round() as i32,
                                    (g.h * 20.0).round() as i32,
                                );
                                if seen_local.insert(key) {
                                    gs.push(g);
                                }
                            }
                        }
                    }
                }
                (true, gs)
            })
            .collect()
    });

    let mut seen: HashSet<(usize, usize, i32, i32, i32)> = HashSet::new();
    let mut lib = Vec::new();
    let mut donors = 0usize;
    let mut arm1 = 0usize;
    let mut arm2 = 0usize;
    for (had, gs) in per_donor {
        if had {
            donors += 1;
        }
        for g in gs {
            let key = (
                g.donor_n,
                g.squares.len(),
                (g.w * 20.0).round() as i32,
                (g.h * 20.0).round() as i32,
                (g.f_donor * 1000.0).round() as i32,
            );
            if seen.insert(key) {
                if g.is_two_arm {
                    arm2 += 1;
                } else {
                    arm1 += 1;
                }
                lib.push(g);
            }
        }
    }
    println!(
        "[oblique-stretch] harvested {} donors -> {} gadgets (1arm={}, 2arm={}) in {:.2}s",
        donors,
        lib.len(),
        arm1,
        arm2,
        t0.elapsed().as_secs_f64()
    );
    lib
}

/// Drop `squares.len() - n` squares with largest total pairwise overlap (tie-broken by max boundary protrusion).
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

/// Zero-inflation direct SLP first, then gentle fixed-L L-BFGS (+0.003/+0.008) fallback -> SLP.
fn gentle_untangle_and_compact(
    slp_ctx: &mut HighsCtx,
    lbfgs: &mut Lbfgs,
    raw_squares: Vec<Square>,
    n: usize,
    l_box: f64,
    cur_l: f64,
    clearance: f64,
) -> Option<(Packing, f64, bool)> {
    if raw_squares.len() < n {
        return None;
    }
    let sq = if raw_squares.len() > n {
        prune_to_n(raw_squares, n, l_box)
    } else {
        raw_squares
    };
    let mut p0 = Packing { n, squares: sq };
    center_packing(&mut p0);

    let mut best_feasible: Option<(Packing, f64)> = None;
    if let Some(res) = slp_compact_with_ctx(slp_ctx, &p0, 0.0, 90, 0.02, 1e-11) {
        if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
            best_feasible = Some((res.packing, res.l_side));
        }
    }

    let need_fb = match &best_feasible {
        Some((_, l)) => *l >= cur_l - 1e-9,
        None => true,
    };
    if need_fb {
        let params = EnergyParams {
            clearance: 1e-4,
            eps_abs: 1e-6,
            tau_smin: 1e-4,
            wall_weight: 2.0,
            pair_weight: 1.0,
        };
        for &pad in &[0.003, 0.008] {
            let l_try = l_box + pad;
            let mut can0 = p0.clone();
            can0.canonicalize();
            let mut x = can0.to_vec();
            lbfgs.minimize_fixed_l(&mut x, n, l_try, &params, 140, 1e-10);
            let mut relaxed = Packing::from_vec(n, &x);
            center_packing(&mut relaxed);
            if let Some(res) = slp_compact_with_ctx(slp_ctx, &relaxed, 0.0, 90, 0.02, 1e-11) {
                if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
                    let take = match &best_feasible {
                        Some((_, bl)) => res.l_side < *bl,
                        None => true,
                    };
                    if take {
                        best_feasible = Some((res.packing, res.l_side));
                    }
                    if res.l_side < cur_l - 1e-9 {
                        break;
                    }
                }
            }
        }
    }

    let (p_feas, l_feas) = best_feasible?;
    if l_feas < cur_l - 1e-9 {
        if let Some(pol) = slp_polish(&p_feas, clearance) {
            if max_overlap(&pol.packing.squares, 0.0) <= 0.0 && pol.l_side < cur_l - 1e-10 {
                return Some((pol.packing, pol.l_side, true));
            }
        }
    }
    Some((p_feas, l_feas, false))
}

#[allow(clippy::too_many_arguments)]
pub fn run_oblique_stretch(
    store_dir: &Path,
    target_ns: &[usize],
    ov_tol: f64,
    max_milp: usize,
    threads: usize,
    clearance: f64,
    out_jsonl: &Path,
) -> Result<(), String> {
    let store = load_all_store(store_dir);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon build: {}", e))?;

    let lib = build_gadget_library(&store, &pool);

    for &n in target_ns {
        if n == 0 || n >= store.len() {
            continue;
        }
        let Some((_, cur_l)) = &store[n] else {
            continue;
        };
        let cur_l = *cur_l;
        let k = (cur_l + 1e-9).floor() as usize;
        let f_cur = (cur_l - k as f64).max(0.0);
        let t_n = Instant::now();

        // Filter & score matching gadgets (check both 0° and 90° orientation)
        let mut matches: Vec<(f64, usize, bool)> = Vec::new();
        for (gi, g) in lib.iter().enumerate() {
            if g.donor_n == n && g.tag.ends_with("raw") {
                continue;
            }
            if g.f_donor > f_cur + 0.015 {
                continue;
            }
            let fit0 = g.w <= cur_l + 0.05 && g.h <= cur_l + 0.05;
            let fit90 = g.h <= cur_l + 0.05 && g.w <= cur_l + 0.05;
            if !fit0 && !fit90 {
                continue;
            }
            let rot90 = !fit0;
            // Rank: strongly prefer strictly tighter f_donor < f_cur, high aspect span close to cur_l, low ov_int
            let df = g.f_donor - f_cur;
            let f_bonus = if df < -5e-5 && df > -0.045 {
                10.0 - 120.0 * (df + 0.006).abs()
            } else if df < -5e-5 {
                3.0 + df * 10.0
            } else {
                -30.0 * df
            };
            let span_ratio = (g.w.max(g.h) / cur_l).min(1.0);
            let two_arm_bonus = if g.is_two_arm { 2.5 } else { 0.0 };
            let ov_pen = g.ov_int * 35.0;
            let density_bonus = (g.squares.len() as f64 / (n as f64).max(1.0)) * 6.0;
            let score = f_bonus + 4.0 * span_ratio + two_arm_bonus + density_bonus - ov_pen;
            matches.push((score, gi, rot90));
        }

        matches.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        matches.truncate(max_milp);
        let tried = matches.len();

        let hits: Vec<(Vec<Square>, f64, String)> = pool.install(|| {
            matches
                .par_iter()
                .map_init(
                    || HighsMipCtx::new(0.8),
                    |mip_ctx, &(_, gi, rot90)| {
                        let g = &lib[gi];
                        let l_box = if g.f_donor < f_cur - 0.0002 {
                            (k as f64 + g.f_donor + 0.0025).min(cur_l - 0.0002)
                        } else {
                            cur_l - 0.0002
                        };
                        let base_sq: Vec<Square> = if rot90 {
                            g.squares
                                .iter()
                                .map(|s| Square {
                                    x: s.y,
                                    y: s.x,
                                    angle: normalize_angle(-s.angle),
                                })
                                .collect()
                        } else {
                            g.squares.clone()
                        };
                        let (x0, y0, x1, y1) = bounding_box(&base_sq);
                        let shifts = [
                            (-x0, -y0, "bl"),
                            (l_box - x1, l_box - y1, "tr"),
                            ((-x0).floor(), (-y0).floor(), "nat"),
                            (l_box - x1, -y0, "br"),
                        ];
                        let mut best_hit: Option<(Vec<Square>, f64, String)> = None;
                        let mut best_cnt = 0usize;
                        for (sx, sy, sname) in shifts {
                            let nx0 = x0 + sx;
                            let ny0 = y0 + sy;
                            let nx1 = x1 + sx;
                            let ny1 = y1 + sy;
                            if nx0 < -0.03 || ny0 < -0.03 || nx1 > l_box + 0.03 || ny1 > l_box + 0.03 {
                                continue;
                            }
                            let t_placed: Vec<Square> = base_sq
                                .iter()
                                .map(|s| Square {
                                    x: s.x + sx,
                                    y: s.y + sy,
                                    angle: s.angle,
                                })
                                .collect();
                            let u_milp = milp_upright_refill(mip_ctx, &t_placed, l_box, ov_tol);
                            let tot = t_placed.len() + u_milp.len();
                            if tot >= n && tot > best_cnt {
                                best_cnt = tot;
                                let mut full = u_milp;
                                full.extend_from_slice(&t_placed);
                                best_hit = Some((full, l_box, format!("{}_{}", g.tag, sname)));
                            }
                        }
                        best_hit
                    },
                )
                .flatten()
                .collect()
        });

        let hits_ge_n = hits.len();
        let out_mtx = Mutex::new(());
        let slp_results: Vec<(f64, bool, String, bool)> = pool.install(|| {
            hits.par_iter()
                .map_init(
                    || (HighsCtx::new(), Lbfgs::new(12)),
                    |(slp_ctx, lbfgs), (sq, l_box, tag)| {
                        match gentle_untangle_and_compact(
                            slp_ctx,
                            lbfgs,
                            sq.clone(),
                            n,
                            *l_box,
                            cur_l,
                            clearance,
                        ) {
                            Some((p, fl, is_win)) => {
                                if is_win {
                                    let _g = out_mtx.lock().unwrap();
                                    let rec = p.to_candidate_record_verbatim(&format!("oblique_{}", tag));
                                    let _ = append_candidate_jsonl(out_jsonl, &rec);
                                }
                                (fl, is_win, tag.clone(), true)
                            }
                            None => (f64::INFINITY, false, tag.clone(), false),
                        }
                    },
                )
                .collect()
        });

        let mut slp_ok = 0usize;
        let mut wins = 0usize;
        let mut best_l = f64::INFINITY;
        let mut best_tag = String::new();
        for (fl, is_win, tag, ok) in slp_results {
            if ok {
                slp_ok += 1;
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
        println!(
            "[oblique] n={:4} cur={:.6} | tried={:3} hits>=n={:3} slp_ok={:3} wins={} best_L={} (delta={}) [{}] | {:.1}s",
            n,
            cur_l,
            tried,
            hits_ge_n,
            slp_ok,
            wins,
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
    fn test_oblique_splice_m962_and_m794() {
        let (p962_raw, _) = Packing::load_store_json(Path::new("../solutions/best/n_0962.json"))
            .expect("load n_0962");
        let mut p962 = p962_raw;
        p962.canonicalize();
        let c962 = extract_tilted_components(&p962);
        assert_eq!(c962.len(), 1, "n_0962 should have 1 tilted component");
        let p0s = detect_periods(&c962[0], 6);
        assert!(
            p0s.iter().any(|&(dx, dy)| (dx.abs() == 1 && (dy.abs() == 4 || dy.abs() == 5))),
            "expected (±1,±4/5) period in n_0962, got {:?}",
            p0s
        );
        let mut found_clean_962 = false;
        for &(dx, dy) in &p0s {
            if dx.abs() == 1 && (dy.abs() == 4 || dy.abs() == 5) {
                for v in lane_splice_component(&c962[0], dx, dy, -1) {
                    if v.ov_int <= 1e-5 && v.squares.len() >= 230 {
                        found_clean_962 = true;
                        let mut mip = HighsMipCtx::new(1.0);
                        let u = milp_upright_refill(&mut mip, &v.squares, 27.491, 0.015);
                        assert!(u.len() >= 400, "expected >=400 upright refill on spliced n_0962, got {}", u.len());
                        break;
                    }
                }
            }
        }
        assert!(found_clean_962, "expected clean lane-normal shrink splice on n_0962");

        let (p794_raw, _) = Packing::load_store_json(Path::new("../solutions/best/n_0794.json"))
            .expect("load n_0794");
        let mut p794 = p794_raw;
        p794.canonicalize();
        let c794 = extract_tilted_components(&p794);
        assert!(c794.len() >= 2, "n_0794 should have 2 tilted components");
        let pa = detect_periods(&c794[0], 4);
        let pb = detect_periods(&c794[1], 4);
        let mut found_clean_794 = false;
        for &(dx0, dy0) in &pa {
            for v0 in lane_splice_component(&c794[0], dx0, dy0, -1) {
                if v0.ov_int > 1e-5 {
                    continue;
                }
                for &(dx1, dy1) in &pb {
                    for v1 in lane_splice_component(&c794[1], dx1, dy1, -1) {
                        if v1.ov_int <= 1e-5 && cross_max_ov(&v0.squares, &v1.squares) <= 1e-5 {
                            found_clean_794 = true;
                        }
                    }
                }
            }
        }
        assert!(found_clean_794, "expected clean 2-arm shrink splice on n_0794");
    }
}
