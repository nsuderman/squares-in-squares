use crate::closure::load_all_store;
use crate::dd_sat::center_packing;
use crate::fault_dp::{normalize_gadget, pareto_prune_gadgets, RectGadget};
use crate::geom::{bounding_box, max_overlap, sat_overlap_exact};
use crate::hopper::find_top_voids;
use crate::lbfgs::Lbfgs;
use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use crate::polish::coarse_untangle;
use crate::slp::{slp_compact_with_ctx, slp_polish, slp_rect_compact_with_ctx, HighsCtx};
use rayon::prelude::*;
use std::collections::{HashSet, VecDeque};
use std::path::Path;
use std::time::Instant;

#[inline]
fn sq_half_ext(angle: f64) -> f64 {
    let (sa, ca) = angle.sin_cos();
    0.5 * (ca.abs() + sa.abs())
}

#[inline]
fn clears_ov(cand: Square, others: &[Square], ov_tol: f64) -> bool {
    let side = 1.0 - ov_tol;
    if side <= 0.0 {
        return true;
    }
    let max_d2 = (side * std::f64::consts::SQRT_2 + 1e-6).powi(2);
    for &e in others {
        let dx = e.x - cand.x;
        let dy = e.y - cand.y;
        if dx * dx + dy * dy >= max_d2 {
            continue;
        }
        if sat_overlap_exact(cand, e, side) > 0.0 {
            return false;
        }
    }
    true
}

#[inline]
fn fits_in_rect(s: Square, w: f64, h: f64, margin: f64) -> bool {
    let r = sq_half_ext(s.angle);
    s.x - r >= margin && s.x + r <= w - margin && s.y - r >= margin && s.y + r <= h - margin
}

#[derive(Clone, Debug)]
pub struct LaneDesc {
    pub squares: Vec<Square>,
    pub mean_x: f64,
    pub mean_y: f64,
    pub lane_coord: f64,
    pub max_dev: f64,
}

#[derive(Clone, Debug)]
pub struct BandDesc {
    pub donor_n: usize,
    pub sign: i8, // +1 or -1
    pub med_angle: f64,
    pub is_v_lanes: bool, // true: const v = -x sin + y cos (vertical-ish band)
    pub lanes: Vec<LaneDesc>,
    pub total_tilted: usize,
    pub med_lane_dev: f64,
    pub period_q: usize,
    pub period_dx: f64,
    pub period_dy: f64,
    pub period_err: f64,
    pub x0: f64,
    pub x1: f64,
    pub y0: f64,
    pub y1: f64,
}

fn shift_to_origin(p: &Packing) -> (Vec<Square>, f64) {
    let (min_x, min_y, max_x, max_y) = bounding_box(&p.squares);
    let l = (max_x - min_x).max(max_y - min_y);
    let sqs = p
        .squares
        .iter()
        .map(|s| Square {
            x: s.x - min_x,
            y: s.y - min_y,
            angle: normalize_angle(s.angle),
        })
        .collect();
    (sqs, l)
}

fn split_lanes(comp: &[Square], med_a: f64, is_v: bool) -> (Vec<LaneDesc>, f64) {
    let (sa, ca) = med_a.sin_cos();
    let mut items: Vec<(f64, f64, Square)> = comp
        .iter()
        .map(|&s| {
            let u = s.x * ca + s.y * sa;
            let v = -s.x * sa + s.y * ca;
            if is_v {
                (v, u, s)
            } else {
                (u, v, s)
            }
        })
        .collect();
    items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    let mut groups: Vec<Vec<(f64, f64, Square)>> = Vec::new();
    for it in items {
        if let Some(last) = groups.last_mut() {
            let prev_c = last.last().unwrap().0;
            if it.0 - prev_c > 0.45 {
                groups.push(vec![it]);
            } else {
                last.push(it);
            }
        } else {
            groups.push(vec![it]);
        }
    }

    let mut lanes = Vec::with_capacity(groups.len());
    let mut devs = Vec::new();
    for mut g in groups {
        g.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let cnt = g.len() as f64;
        let mean_c = g.iter().map(|x| x.0).sum::<f64>() / cnt;
        let max_dev = g
            .iter()
            .map(|x| (x.0 - mean_c).abs())
            .fold(0.0f64, f64::max);
        if g.len() >= 3 {
            devs.push(max_dev);
        }
        let mean_x = g.iter().map(|x| x.2.x).sum::<f64>() / cnt;
        let mean_y = g.iter().map(|x| x.2.y).sum::<f64>() / cnt;
        let squares = g.into_iter().map(|x| x.2).collect();
        lanes.push(LaneDesc {
            squares,
            mean_x,
            mean_y,
            lane_coord: mean_c,
            max_dev,
        });
    }
    devs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_dev = if devs.is_empty() {
        1.0
    } else {
        devs[devs.len() / 2]
    };
    (lanes, med_dev)
}

fn measure_lane_shift(lanes: &[LaneDesc], r_a: usize, r_b: usize, med_a: f64, is_v: bool) -> (f64, f64) {
    let la = &lanes[r_a];
    let lb = &lanes[r_b];
    if la.squares.is_empty() || lb.squares.is_empty() {
        return (lb.mean_x - la.mean_x, lb.mean_y - la.mean_y);
    }
    if la.squares.len() == lb.squares.len() {
        let mut dxs: Vec<f64> = la
            .squares
            .iter()
            .zip(lb.squares.iter())
            .map(|(a, b)| b.x - a.x)
            .collect();
        let mut dys: Vec<f64> = la
            .squares
            .iter()
            .zip(lb.squares.iter())
            .map(|(a, b)| b.y - a.y)
            .collect();
        dxs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        dys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        return (dxs[dxs.len() / 2], dys[dys.len() / 2]);
    }
    // Align endpoints along the lane direction so width mismatch of 1 doesn't skew dx, dy by 0.5
    let (sa, ca) = med_a.sin_cos();
    let proj_along = |s: &Square| if is_v { s.x * ca + s.y * sa } else { -s.x * sa + s.y * ca };
    let mut best_dx = lb.mean_x - la.mean_x;
    let mut best_dy = lb.mean_y - la.mean_y;
    if la.squares.len() >= 2 && lb.squares.len() >= 2 {
        let mut dxs = Vec::new();
        let mut dys = Vec::new();
        let pa0 = proj_along(&la.squares[0]);
        let pb0 = proj_along(&lb.squares[0]);
        if (pb0 - pa0).abs() < 0.7 {
            dxs.push(lb.squares[0].x - la.squares[0].x);
            dys.push(lb.squares[0].y - la.squares[0].y);
        }
        let al = la.squares.last().unwrap();
        let bl = lb.squares.last().unwrap();
        if (proj_along(bl) - proj_along(al)).abs() < 0.7 {
            dxs.push(bl.x - al.x);
            dys.push(bl.y - al.y);
        }
        if !dxs.is_empty() {
            best_dx = dxs.iter().sum::<f64>() / dxs.len() as f64;
            best_dy = dys.iter().sum::<f64>() / dys.len() as f64;
        }
    }
    (best_dx, best_dy)
}

fn detect_period(lanes: &[LaneDesc], med_a: f64, is_v: bool) -> (usize, f64, f64, f64) {
    let m = lanes.len();
    let mut best = (1usize, 0.0f64, 0.0f64, 1.0f64);
    let mut best_err = f64::INFINITY;
    for q in 1..=6usize {
        if m < q + 5 {
            continue;
        }
        let mut errs = Vec::new();
        let mut dxs = Vec::new();
        let mut dys = Vec::new();
        let lo = 2usize.min(m);
        let hi = m.saturating_sub(q + 2);
        for r in lo..hi {
            let l1 = lanes[r].squares.len();
            let l2 = lanes[r + q].squares.len();
            if l1 < 3 || l2 < 3 || l1.abs_diff(l2) > 1 {
                continue;
            }
            let (dx, dy) = measure_lane_shift(lanes, r, r + q, med_a, is_v);
            let err = (dx - dx.round()).abs() + (dy - dy.round()).abs();
            errs.push(err);
            dxs.push(dx);
            dys.push(dy);
        }
        if errs.len() < 2 {
            continue;
        }
        errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        dxs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        dys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_err = errs[errs.len() / 2];
        if med_err < best_err - 0.015 {
            best_err = med_err;
            best = (q, dxs[dxs.len() / 2], dys[dys.len() / 2], med_err);
        }
    }
    best
}

/// Extract clean tilted bands and their exact parallel lane decompositions from a packing.
pub fn extract_bands(p: &Packing, donor_n: usize) -> Vec<BandDesc> {
    let (sqs, _l) = shift_to_origin(p);
    let thr = 5.0f64.to_radians();
    let mut out = Vec::new();

    for sign in [1i8, -1i8] {
        let group: Vec<Square> = sqs
            .iter()
            .copied()
            .filter(|s| {
                if sign > 0 {
                    s.angle >= thr
                } else {
                    s.angle <= -thr
                }
            })
            .collect();
        if group.len() < 24 {
            continue;
        }

        // Spatial connected components (center distance < 1.85)
        let mut visited = vec![false; group.len()];
        let d2_thr = 1.85 * 1.85;
        for start in 0..group.len() {
            if visited[start] {
                continue;
            }
            let mut q = VecDeque::new();
            visited[start] = true;
            q.push_back(start);
            let mut comp = Vec::new();
            while let Some(u) = q.pop_front() {
                comp.push(group[u]);
                for v in 0..group.len() {
                    if !visited[v] {
                        let dx = group[v].x - group[u].x;
                        let dy = group[v].y - group[u].y;
                        if dx * dx + dy * dy < d2_thr {
                            visited[v] = true;
                            q.push_back(v);
                        }
                    }
                }
            }
            if comp.len() < 24 {
                continue;
            }

            let mut angs: Vec<f64> = comp.iter().map(|s| s.angle).collect();
            angs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let med_a = angs[angs.len() / 2];

            let (lanes_v, dev_v) = split_lanes(&comp, med_a, true);
            let (lanes_u, dev_u) = split_lanes(&comp, med_a, false);
            let (is_v_lanes, lanes, med_lane_dev) = if lanes_v.len() >= 6 && (lanes_u.len() < 6 || dev_v <= dev_u) {
                (true, lanes_v, dev_v)
            } else if lanes_u.len() >= 6 {
                (false, lanes_u, dev_u)
            } else if dev_v <= dev_u {
                (true, lanes_v, dev_v)
            } else {
                (false, lanes_u, dev_u)
            };

            let (period_q, period_dx, period_dy, period_err) =
                detect_period(&lanes, med_a, is_v_lanes);

            let (x0, y0, x1, y1) = bounding_box(&comp);
            out.push(BandDesc {
                donor_n,
                sign,
                med_angle: med_a,
                is_v_lanes,
                lanes,
                total_tilted: comp.len(),
                med_lane_dev,
                period_q,
                period_dx,
                period_dy,
                period_err,
                x0,
                x1,
                y0,
                y1,
            });
        }
    }
    out.sort_by(|a, b| b.total_tilted.cmp(&a.total_tilted));
    out
}

/// Apply an exact interior lane splice (`delta_m < 0` removes lanes, `delta_m > 0` duplicates lanes)
/// shifting all lanes past the cut by the EXACT measured lane-to-lane vector `(dx, dy)`.
pub fn splice_band_lanes(band: &BandDesc, r_cut: usize, delta_m: isize) -> Option<Vec<Square>> {
    let m = band.lanes.len();
    if delta_m == 0 {
        let mut out = Vec::with_capacity(band.total_tilted);
        for l in &band.lanes {
            out.extend_from_slice(&l.squares);
        }
        return Some(out);
    }
    if delta_m < 0 {
        let del = (-delta_m) as usize;
        if r_cut < 1 || r_cut + del >= m.saturating_sub(1) {
            return None;
        }
        let (dx, dy) = measure_lane_shift(&band.lanes, r_cut, r_cut + del, band.med_angle, band.is_v_lanes);
        let mut out = Vec::with_capacity(band.total_tilted);
        for r in 0..r_cut {
            out.extend_from_slice(&band.lanes[r].squares);
        }
        for r in (r_cut + del)..m {
            for &s in &band.lanes[r].squares {
                out.push(Square {
                    x: s.x - dx,
                    y: s.y - dy,
                    angle: s.angle,
                });
            }
        }
        Some(out)
    } else {
        let add = delta_m as usize;
        if r_cut < 1 || r_cut + add >= m.saturating_sub(1) {
            return None;
        }
        let (dx, dy) = measure_lane_shift(&band.lanes, r_cut, r_cut + add, band.med_angle, band.is_v_lanes);
        let mut out = Vec::with_capacity(band.total_tilted + add * 12);
        for r in 0..(r_cut + add) {
            out.extend_from_slice(&band.lanes[r].squares);
        }
        for r in r_cut..m {
            for &s in &band.lanes[r].squares {
                out.push(Square {
                    x: s.x + dx,
                    y: s.y + dy,
                    angle: s.angle,
                });
            }
        }
        Some(out)
    }
}

/// Widen (+1) or narrow (-1) every interior lane along the lane's own axis.
fn resize_band_width(band: &BandDesc, dw: i8, side_hi: bool) -> Vec<Square> {
    let (sa, ca) = band.med_angle.sin_cos();
    let (ux, uy) = if band.is_v_lanes { (ca, sa) } else { (-sa, ca) };
    let step = 1.0 + 1e-4;
    let mut out = Vec::with_capacity(band.total_tilted + band.lanes.len());
    for l in &band.lanes {
        if dw < 0 {
            if l.squares.len() <= 2 {
                out.extend_from_slice(&l.squares);
            } else if side_hi {
                out.extend_from_slice(&l.squares[..l.squares.len() - 1]);
            } else {
                out.extend_from_slice(&l.squares[1..]);
            }
        } else {
            out.extend_from_slice(&l.squares);
            if l.squares.len() >= 4 {
                if side_hi {
                    let s = *l.squares.last().unwrap();
                    out.push(Square {
                        x: s.x + ux * step,
                        y: s.y + uy * step,
                        angle: s.angle,
                    });
                } else {
                    let s = l.squares[0];
                    out.push(Square {
                        x: s.x - ux * step,
                        y: s.y - uy * step,
                        angle: s.angle,
                    });
                }
            }
        }
    }
    out
}

/// Pack one vertical column `x` with upright squares from BOTH bottom (`y = 0.5 + j`)
/// and top (`y = h - 0.5 - j`), clearing tilted obstacles and already-placed uprights,
/// plus an interior pass for 2-band columns.
fn pack_col_dual_end(
    x: f64,
    tilted: &[Square],
    other_up: &[Square],
    h: f64,
    ov_tol: f64,
) -> Vec<Square> {
    let k_y = (h + 1e-6).floor() as usize;
    let side = 1.0 - ov_tol;
    let col_obs: Vec<Square> = tilted
        .iter()
        .copied()
        .filter(|t| (t.x - x).abs() < 1.35)
        .collect();
    let up_obs: Vec<Square> = other_up
        .iter()
        .copied()
        .filter(|u| (u.x - x).abs() < side - 1e-6)
        .collect();

    let ok_y = |y: f64, placed: &[Square]| -> bool {
        if y < 0.5 - 1e-9 || y > h - 0.5 + 1e-9 {
            return false;
        }
        for u in &up_obs {
            if (u.y - y).abs() < side - 1e-6 {
                return false;
            }
        }
        for p in placed {
            if (p.y - y).abs() < side - 1e-6 {
                return false;
            }
        }
        clears_ov(Square { x, y, angle: 0.0 }, &col_obs, ov_tol)
    };

    let mut placed = Vec::with_capacity(k_y);
    for j in 0..k_y {
        let y = 0.5 + j as f64;
        if ok_y(y, &placed) {
            placed.push(Square { x, y, angle: 0.0 });
        } else {
            break;
        }
    }
    for j in 0..k_y {
        let y = h - 0.5 - j as f64;
        if ok_y(y, &placed) {
            placed.push(Square { x, y, angle: 0.0 });
        } else {
            break;
        }
    }
    for j in 0..k_y {
        let y = 0.5 + j as f64;
        if ok_y(y, &placed) {
            placed.push(Square { x, y, angle: 0.0 });
        }
    }
    for j in 0..k_y {
        let y = h - 0.5 - j as f64;
        if ok_y(y, &placed) {
            placed.push(Square { x, y, angle: 0.0 });
        }
    }
    placed
}

/// Pack one horizontal row `y` with upright squares from BOTH left (`x = 0.5 + i`)
/// and right (`x = w - 0.5 - i`), clearing tilted obstacles and already-placed uprights.
fn pack_row_dual_end(
    y: f64,
    tilted: &[Square],
    other_up: &[Square],
    w: f64,
    ov_tol: f64,
) -> Vec<Square> {
    let k_x = (w + 1e-6).floor() as usize;
    let side = 1.0 - ov_tol;
    let row_obs: Vec<Square> = tilted
        .iter()
        .copied()
        .filter(|t| (t.y - y).abs() < 1.35)
        .collect();
    let up_obs: Vec<Square> = other_up
        .iter()
        .copied()
        .filter(|u| (u.y - y).abs() < side - 1e-6)
        .collect();

    let ok_x = |x: f64, placed: &[Square]| -> bool {
        if x < 0.5 - 1e-9 || x > w - 0.5 + 1e-9 {
            return false;
        }
        for u in &up_obs {
            if (u.x - x).abs() < side - 1e-6 {
                return false;
            }
        }
        for p in placed {
            if (p.x - x).abs() < side - 1e-6 {
                return false;
            }
        }
        clears_ov(Square { x, y, angle: 0.0 }, &row_obs, ov_tol)
    };

    let mut placed = Vec::with_capacity(k_x);
    for i in 0..k_x {
        let x = 0.5 + i as f64;
        if ok_x(x, &placed) {
            placed.push(Square { x, y, angle: 0.0 });
        } else {
            break;
        }
    }
    for i in 0..k_x {
        let x = w - 0.5 - i as f64;
        if ok_x(x, &placed) {
            placed.push(Square { x, y, angle: 0.0 });
        } else {
            break;
        }
    }
    for i in 0..k_x {
        let x = 0.5 + i as f64;
        if ok_x(x, &placed) {
            placed.push(Square { x, y, angle: 0.0 });
        }
    }
    for i in 0..k_x {
        let x = w - 0.5 - i as f64;
        if ok_x(x, &placed) {
            placed.push(Square { x, y, angle: 0.0 });
        }
    }
    placed
}

/// Free-boundary dual-end column/row upright packer inside `[0, w] × [0, h]`.
/// Tries Left-First, Right-First, and all disjoint splits, keeping the maximum upright count.
pub(crate) fn retile_dual_wall_upright(
    tilted: &[Square],
    w: f64,
    h: f64,
    vertical_band: bool,
    ov_tol: f64,
) -> Vec<Square> {
    let mut best_up: Vec<Square> = Vec::new();
    let nx_max = (w + 1e-6).floor() as usize;
    let ny_max = (h + 1e-6).floor() as usize;

    if vertical_band {
        let mut up_a = Vec::with_capacity(nx_max * ny_max);
        for i in 0..nx_max {
            let x = 0.5 + i as f64;
            if x > w - 0.5 + 1e-9 {
                break;
            }
            let col = pack_col_dual_end(x, tilted, &up_a, h, ov_tol);
            up_a.extend(col);
        }
        for i in 0..nx_max {
            let x = w - 0.5 - i as f64;
            if x < 0.5 - 1e-9 {
                break;
            }
            let col = pack_col_dual_end(x, tilted, &up_a, h, ov_tol);
            up_a.extend(col);
        }
        if up_a.len() > best_up.len() {
            best_up = up_a;
        }

        let mut up_b = Vec::with_capacity(nx_max * ny_max);
        for i in 0..nx_max {
            let x = w - 0.5 - i as f64;
            if x < 0.5 - 1e-9 {
                break;
            }
            let col = pack_col_dual_end(x, tilted, &up_b, h, ov_tol);
            up_b.extend(col);
        }
        for i in 0..nx_max {
            let x = 0.5 + i as f64;
            if x > w - 0.5 + 1e-9 {
                break;
            }
            let col = pack_col_dual_end(x, tilted, &up_b, h, ov_tol);
            up_b.extend(col);
        }
        if up_b.len() > best_up.len() {
            best_up = up_b;
        }

        if nx_max >= 3 {
            let empty: [Square; 0] = [];
            let left_cols: Vec<Vec<Square>> = (0..nx_max)
                .map(|i| pack_col_dual_end(0.5 + i as f64, tilted, &empty, h, ov_tol))
                .collect();
            let right_cols: Vec<Vec<Square>> = (0..nx_max)
                .map(|i| pack_col_dual_end(w - 0.5 - i as f64, tilted, &empty, h, ov_tol))
                .collect();
            let mut l_pref = vec![0usize; nx_max + 1];
            let mut r_pref = vec![0usize; nx_max + 1];
            for i in 0..nx_max {
                l_pref[i + 1] = l_pref[i] + left_cols[i].len();
                r_pref[i + 1] = r_pref[i] + right_cols[i].len();
            }
            let mut best_split = None;
            let mut best_cnt = best_up.len();
            for sp in 0..=nx_max {
                let c = l_pref[sp] + r_pref[nx_max - sp];
                if c > best_cnt {
                    best_cnt = c;
                    best_split = Some(sp);
                }
            }
            if let Some(sp) = best_split {
                let mut up_c = Vec::with_capacity(best_cnt);
                for i in 0..sp {
                    up_c.extend_from_slice(&left_cols[i]);
                }
                for i in 0..(nx_max - sp) {
                    up_c.extend_from_slice(&right_cols[i]);
                }
                best_up = up_c;
            }
        }
    } else {
        let mut up_a = Vec::with_capacity(nx_max * ny_max);
        for j in 0..ny_max {
            let y = 0.5 + j as f64;
            if y > h - 0.5 + 1e-9 {
                break;
            }
            let row = pack_row_dual_end(y, tilted, &up_a, w, ov_tol);
            up_a.extend(row);
        }
        for j in 0..ny_max {
            let y = h - 0.5 - j as f64;
            if y < 0.5 - 1e-9 {
                break;
            }
            let row = pack_row_dual_end(y, tilted, &up_a, w, ov_tol);
            up_a.extend(row);
        }
        if up_a.len() > best_up.len() {
            best_up = up_a;
        }

        let mut up_b = Vec::with_capacity(nx_max * ny_max);
        for j in 0..ny_max {
            let y = h - 0.5 - j as f64;
            if y < 0.5 - 1e-9 {
                break;
            }
            let row = pack_row_dual_end(y, tilted, &up_b, w, ov_tol);
            up_b.extend(row);
        }
        for j in 0..ny_max {
            let y = 0.5 + j as f64;
            if y > h - 0.5 + 1e-9 {
                break;
            }
            let row = pack_row_dual_end(y, tilted, &up_b, w, ov_tol);
            up_b.extend(row);
        }
        if up_b.len() > best_up.len() {
            best_up = up_b;
        }

        if ny_max >= 3 {
            let empty: [Square; 0] = [];
            let bot_rows: Vec<Vec<Square>> = (0..ny_max)
                .map(|j| pack_row_dual_end(0.5 + j as f64, tilted, &empty, w, ov_tol))
                .collect();
            let top_rows: Vec<Vec<Square>> = (0..ny_max)
                .map(|j| pack_row_dual_end(h - 0.5 - j as f64, tilted, &empty, w, ov_tol))
                .collect();
            let mut b_pref = vec![0usize; ny_max + 1];
            let mut t_pref = vec![0usize; ny_max + 1];
            for j in 0..ny_max {
                b_pref[j + 1] = b_pref[j] + bot_rows[j].len();
                t_pref[j + 1] = t_pref[j] + top_rows[j].len();
            }
            let mut best_split = None;
            let mut best_cnt = best_up.len();
            for sp in 0..=ny_max {
                let c = b_pref[sp] + t_pref[ny_max - sp];
                if c > best_cnt {
                    best_cnt = c;
                    best_split = Some(sp);
                }
            }
            if let Some(sp) = best_split {
                let mut up_c = Vec::with_capacity(best_cnt);
                for j in 0..sp {
                    up_c.extend_from_slice(&bot_rows[j]);
                }
                for j in 0..(ny_max - sp) {
                    up_c.extend_from_slice(&top_rows[j]);
                }
                best_up = up_c;
            }
        }
    }
    best_up
}

/// Fast corner/pocket upright fill using a 4-phase half-unit scan.
fn greedy_fill_upright_pockets(tilted: &[Square], upright: &mut Vec<Square>, w: f64, h: f64, ov_tol: f64) {
    let mut all = Vec::with_capacity(tilted.len() + upright.len() + 16);
    all.extend_from_slice(tilted);
    all.extend_from_slice(upright);
    for (ox, oy) in [(0.5, 0.5), (w - 0.5, 0.5), (0.5, h - 0.5), (w - 0.5, h - 0.5)] {
        let sx = if ox < 1.0 { 1.0 } else { -1.0 };
        let sy = if oy < 1.0 { 1.0 } else { -1.0 };
        let nx = (w + 1e-6).floor() as i32;
        let ny = (h + 1e-6).floor() as i32;
        for i in 0..nx {
            let x = ox + sx * i as f64;
            if x < 0.5 - 1e-9 || x > w - 0.5 + 1e-9 {
                continue;
            }
            for j in 0..ny {
                let y = oy + sy * j as f64;
                if y < 0.5 - 1e-9 || y > h - 0.5 + 1e-9 {
                    continue;
                }
                let s = Square { x, y, angle: 0.0 };
                if clears_ov(s, &all, ov_tol) {
                    upright.push(s);
                    all.push(s);
                }
            }
        }
    }
}

fn assemble_target_packing(
    tilted: Vec<Square>,
    mut upright: Vec<Square>,
    target_n: usize,
    l_tgt: f64,
) -> Option<Packing> {
    let total = tilted.len() + upright.len();
    if total < target_n {
        if target_n - total > 4 {
            return None;
        }
        let mut sqs = Vec::with_capacity(target_n);
        sqs.extend(tilted);
        sqs.extend(upright);
        for _ in total..target_n {
            let p_tmp = Packing {
                n: sqs.len(),
                squares: sqs.clone(),
            };
            let voids = find_top_voids(&p_tmp, l_tgt, 0.35, 1);
            if let Some(&(vx, vy, _)) = voids.first() {
                sqs.push(Square {
                    x: vx.clamp(0.5, l_tgt - 0.5),
                    y: vy.clamp(0.5, l_tgt - 0.5),
                    angle: 0.0,
                });
            } else {
                return None;
            }
        }
        let mut p = Packing {
            n: target_n,
            squares: sqs,
        };
        center_packing(&mut p);
        return Some(p);
    }

    if total > target_n {
        let drop_cnt = total - target_n;
        if drop_cnt > upright.len() {
            return None;
        }
        let cx = 0.5 * l_tgt;
        let cy = 0.5 * l_tgt;
        upright.sort_by(|a, b| {
            let da = (a.x - cx).powi(2) + (a.y - cy).powi(2);
            let db = (b.x - cx).powi(2) + (b.y - cy).powi(2);
            da.partial_cmp(&db).unwrap()
        });
        upright.truncate(upright.len() - drop_cnt);
    }

    let mut sqs = Vec::with_capacity(target_n);
    sqs.extend(tilted);
    sqs.extend(upright);
    let mut p = Packing {
        n: target_n,
        squares: sqs,
    };
    center_packing(&mut p);
    Some(p)
}

/// Sub-Engine A: Whole-Packing Cross-k Periodic Band Surgery.
/// Returns `(win_count, seeds_evaluated, slp_ok_count)`.
pub fn run_whole_band_surgery(
    store: &[Option<(Packing, f64)>],
    store_l: &[f64],
    bands_by_n: &[Vec<BandDesc>],
    target_ns: &[usize],
    clearance: f64,
    out_jsonl: &Path,
) -> Result<(usize, usize, usize), String> {
    let t0 = Instant::now();
    let clr = clearance.max(1.5e-13);

    let priority_donors: HashSet<usize> = [
        962, 973, 976, 918, 744, 737, 908, 791, 536, 446, 447, 453, 491, 535, 362, 260, 797, 914,
        979, 685, 585, 632, 738, 851, 853, 970,
    ]
    .into_iter()
    .collect();

    let mut clean_donors: Vec<(usize, f64, usize, f64)> = Vec::new(); // (n, L, k, frac)
    for n in 100..=1000 {
        if let Some(bs) = bands_by_n.get(n) {
            if let Some(b0) = bs.first() {
                if b0.total_tilted >= 30 && b0.med_lane_dev < 0.12 {
                    let l = store_l[n];
                    if l.is_finite() {
                        let k = l.floor() as usize;
                        clean_donors.push((n, l, k, l - k as f64));
                    }
                }
            }
        }
    }
    println!(
        "band-factory whole-surgery: {} clean donors, {} targets",
        clean_donors.len(),
        target_ns.len()
    );

    let mut total_wins = 0usize;
    let mut total_seeds = 0usize;
    let mut total_slp_ok = 0usize;

    for &target_n in target_ns {
        let cur_l = store_l[target_n];
        if !cur_l.is_finite() {
            continue;
        }
        let k_t = cur_l.floor() as usize;
        let f_t = cur_l - k_t as f64;
        let rem_t = target_n as isize - (k_t * k_t) as isize;

        // Pick top matching donors by (priority, frac_diff, k_diff)
        let mut ranked: Vec<(f64, usize, f64, usize)> = clean_donors
            .iter()
            .filter(|&&(dn, _dl, dk, df)| {
                dn != target_n
                    && (dk as isize - k_t as isize).abs() <= 5
                    && (df - f_t).abs() <= 0.08
            })
            .map(|&(dn, dl, dk, df)| {
                let prio_bonus = if priority_donors.contains(&dn) { -0.025 } else { 0.0 };
                let rem_bonus = if rem_t == 1 && dn == 962 { -0.10 } else { 0.0 };
                let score = (df - f_t).abs() + 0.008 * (dk as isize - k_t as isize).abs() as f64 + prio_bonus + rem_bonus;
                (score, dn, dl, dk)
            })
            .collect();
        ranked.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        ranked.truncate(6);

        let mut seeds: Vec<(i32, f64, f64, String, Packing)> = Vec::new();
        let mut seen_sig: HashSet<(usize, String, usize, usize)> = HashSet::new();
        let mut best_tot_seen = 0usize;
        let mut best_tot_info = String::new();

        for &(_, donor_n, donor_l, donor_k) in &ranked {
            let bs = &bands_by_n[donor_n];
            let Some(primary) = bs.first() else { continue };
            let vertical_band = (primary.y1 - primary.y0) >= (primary.x1 - primary.x0);
            let dk = k_t as isize - donor_k as isize;

            for &l_off in &[0.004f64, 0.001f64, -0.002f64] {
                let l_tgt = (cur_l - l_off).max((target_n as f64).sqrt() + 1e-4);
                let mut tilted_variants: Vec<(String, Vec<Square>)> = Vec::new();

                let mut dms: Vec<isize> = Vec::new();
                for d in [dk, dk - 1, dk + 1, dk - 2, dk + 2] {
                    if d != 0 && d >= -8 && d <= 8 && !dms.contains(&d) {
                        dms.push(d);
                    }
                }
                let q = primary.period_q as isize;
                if q > 0 && q <= 8 {
                    let sgn = if l_tgt < donor_l { -1 } else { 1 };
                    for mul in [1isize, 2] {
                        let d = sgn * q * mul;
                        if d >= -8 && d <= 8 && !dms.contains(&d) {
                            dms.push(d);
                        }
                    }
                }
                for dm in dms {
                    let m = primary.lanes.len();
                    let need = dm.unsigned_abs();
                    if m <= need + 3 {
                        continue;
                    }
                    let lo = 2usize.min(m - need - 2);
                    let hi = (m - need - 2).max(lo);
                    let cuts = if hi - lo >= 2 {
                        vec![lo, (lo + hi) / 2, hi]
                    } else {
                        vec![(lo + hi) / 2]
                    };
                    for r_cut in cuts {
                        if let Some(sp) = splice_band_lanes(primary, r_cut, dm) {
                            if sp.len() >= 20 {
                                tilted_variants.push((format!("spl{:+}_r{}", dm, r_cut), sp));
                            }
                        }
                    }
                }

                if l_tgt < donor_l + 0.05 {
                    let base: Vec<Square> = primary
                        .lanes
                        .iter()
                        .flat_map(|l| l.squares.iter().copied())
                        .collect();
                    if base.len() >= 24 {
                        tilted_variants.push(("clip".to_string(), base));
                    }
                }

                for (dw, side_hi) in [(1i8, true), (1, false), (-1, true), (-1, false)] {
                    let rs = resize_band_width(primary, dw, side_hi);
                    if rs.len() >= 24 {
                        tilted_variants.push((
                            format!("w{:+}_{}", dw, if side_hi { "R" } else { "L" }),
                            rs,
                        ));
                    }
                }

                let shifts: &[(f64, f64)] = &[
                    (-1.0, 0.0),
                    (0.0, 0.0),
                    (1.0, 0.0),
                    (0.0, -0.3),
                    (0.0, 0.3),
                    (-1.0, -0.3),
                    (-1.0, 0.3),
                ];

                for (vtag, base_tilted) in tilted_variants {
                    for &(ox, oy) in shifts {
                        let tilted: Vec<Square> = base_tilted
                            .iter()
                            .map(|s| Square {
                                x: s.x + ox,
                                y: s.y + oy,
                                angle: s.angle,
                            })
                            .filter(|s| fits_in_rect(*s, l_tgt, l_tgt, -0.015))
                            .collect();
                        if tilted.len() < 20 {
                            continue;
                        }
                        let mut up =
                            retile_dual_wall_upright(&tilted, l_tgt, l_tgt, vertical_band, 0.045);
                        if tilted.len() + up.len() < target_n {
                            greedy_fill_upright_pockets(&tilted, &mut up, l_tgt, l_tgt, 0.040);
                        }
                        let tot = tilted.len() + up.len();
                        if tot > best_tot_seen {
                            best_tot_seen = tot;
                            best_tot_info = format!(
                                "{}->{} {} ({:+.1},{:+.1}) t={} u={} L={:.4}",
                                donor_n,
                                target_n,
                                vtag,
                                ox,
                                oy,
                                tilted.len(),
                                up.len(),
                                l_tgt
                            );
                        }
                        let stag = format!("{}_o{:+.0}_{:+.1}", vtag, ox, oy);
                        let sig = (donor_n, stag.clone(), tilted.len(), up.len());
                        if !seen_sig.insert(sig) {
                            continue;
                        }
                        if tot + 4 < target_n {
                            continue;
                        }
                        if let Some(p) = assemble_target_packing(tilted, up, target_n, l_tgt) {
                            let ov = max_overlap(&p.squares, 0.0);
                            if ov < 0.35 {
                                let deficit = (target_n as i32 - tot as i32).max(0);
                                let tag = format!("wb_{}->{}_{}", donor_n, target_n, stag);
                                seeds.push((deficit, ov, l_tgt, tag, p));
                            }
                        }
                    }
                }
            }
        }

        // Also try preserving donor's secondary band directly when donor has 2 bands
        for &(_, donor_n, _donor_l, _) in ranked.iter().take(3) {
            let bs = &bands_by_n[donor_n];
            if bs.len() < 2 {
                continue;
            }
            if let Some((ref src_p, _)) = store[donor_n] {
                let (sqs, _) = shift_to_origin(src_p);
                let l_tgt = (cur_l - 0.002).max((target_n as f64).sqrt() + 1e-4);
                let b_tilted: Vec<Square> = sqs
                    .into_iter()
                    .filter(|s| s.angle.abs() >= 5.0f64.to_radians())
                    .filter(|s| fits_in_rect(*s, l_tgt, l_tgt, 0.005))
                    .collect();
                if b_tilted.len() >= 40 {
                    let mut up = retile_dual_wall_upright(&b_tilted, l_tgt, l_tgt, true, 0.05);
                    if b_tilted.len() + up.len() < target_n {
                        greedy_fill_upright_pockets(&b_tilted, &mut up, l_tgt, l_tgt, 0.04);
                    }
                    let tot = b_tilted.len() + up.len();
                    if tot + 3 >= target_n {
                        if let Some(p) = assemble_target_packing(b_tilted, up, target_n, l_tgt) {
                            let ov = max_overlap(&p.squares, 0.0);
                            if ov < 0.25 {
                                let deficit = (target_n as i32 - tot as i32).max(0);
                                seeds.push((
                                    deficit,
                                    ov,
                                    l_tgt,
                                    format!("wb2b_{}->{}", donor_n, target_n),
                                    p,
                                ));
                            }
                        }
                    }
                }
            }
        }

        seeds.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.partial_cmp(&b.1).unwrap())
        });
        seeds.truncate(36);
        total_seeds += seeds.len();

        if seeds.is_empty() {
            println!(
                "  [wb n={:4}] cur={:.6} seeds=0 (best_tot={}/{} via {})",
                target_n, cur_l, best_tot_seen, target_n, best_tot_info
            );
            continue;
        }

        let compacted: Vec<(f64, String, Packing)> = seeds
            .par_iter()
            .filter_map(|(_, _ov, l_tgt, tag, p)| {
                let mut lbfgs = Lbfgs::new(10);
                let unt = coarse_untangle(p, &mut lbfgs, *l_tgt + 0.025, 200);
                let mut ctx = HighsCtx::new();
                ctx.set_time_limit(6.0);
                let res = slp_compact_with_ctx(&mut ctx, &unt, clr, 18, 0.015, 1e-11)?;
                let final_res = if res.l_side < cur_l + 0.01 {
                    slp_compact_with_ctx(&mut ctx, &res.packing, clr, 20, 0.004, 1e-12)
                        .unwrap_or(res)
                } else {
                    res
                };
                Some((final_res.l_side, tag.clone(), final_res.packing))
            })
            .collect();

        total_slp_ok += compacted.len();
        if let Some((best_l, best_tag, best_p)) = compacted
            .iter()
            .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap())
        {
            let gap = *best_l - cur_l;
            println!(
                "  [wb n={:4}] cur={:.8} seeds={:2} slp_ok={:2} best={:.8} (gap={:+.3e}) via {}",
                target_n,
                cur_l,
                seeds.len(),
                compacted.len(),
                best_l,
                gap,
                best_tag
            );
            if gap < -1e-11 {
                let pol = slp_polish(best_p, clr);
                let (win_p, win_l) = match pol {
                    Some(pr) if pr.l_side < *best_l => (pr.packing, pr.l_side),
                    _ => (best_p.clone(), *best_l),
                };
                let cand = win_p.to_candidate_record_verbatim(best_tag);
                append_candidate_jsonl(out_jsonl, &cand)?;
                total_wins += 1;
                eprintln!(
                    "[wb WIN n={:4}] {:.12} -> {:.12} (delta={:+.3e}) via {}",
                    target_n, cur_l, win_l, win_l - cur_l, best_tag
                );
            }
        } else {
            println!(
                "  [wb n={:4}] cur={:.8} seeds={:2} slp_ok= 0",
                target_n,
                cur_l,
                seeds.len()
            );
        }
    }

    println!(
        "band-factory whole-surgery done: seeds={} slp_ok={} wins={} dt={:.2}s",
        total_seeds,
        total_slp_ok,
        total_wins,
        t0.elapsed().as_secs_f64()
    );
    Ok((total_wins, total_seeds, total_slp_ok))
}

/// Flanked slanted-parallelogram rectangular band strip generator.
fn build_parametric_strip(
    w_box: f64,
    h_box: f64,
    theta: f64,
    band_w: f64,
    slant: f64,
    ov_tol: f64,
) -> Option<(Vec<Square>, i32)> {
    let (st, ct) = theta.sin_cos();
    let r_t = 0.5 * (ct.abs() + st.abs());
    let step = 1.0 + 1e-4;
    let diag = (w_box * w_box + h_box * h_box).sqrt() + 2.0;
    let cx = 0.5 * w_box;
    let cy = 0.5 * h_box;
    let j_max = (diag / step).ceil() as i32;
    let i_max = (diag / step).ceil() as i32;
    let half_bw = 0.5 * band_w;

    let mut tilted = Vec::new();
    for j in -j_max..=j_max {
        let v = j as f64 * step;
        for i in -i_max..=i_max {
            let u = i as f64 * step;
            let x = cx + u * ct - v * st;
            let y = cy + u * st + v * ct;
            if x - r_t < 0.0 || x + r_t > w_box || y - r_t < 0.0 || y + r_t > h_box {
                continue;
            }
            let x_mid = cx + slant * (y - cy);
            if (x - x_mid).abs() > half_bw {
                continue;
            }
            tilted.push(Square { x, y, angle: theta });
        }
    }
    if tilted.len() < 12 {
        return None;
    }

    let mut up = retile_dual_wall_upright(&tilted, w_box, h_box, true, ov_tol);
    let base_cap = (w_box.floor() as i32) * (h_box.floor() as i32);
    if (tilted.len() + up.len()) as i32 + 2 < base_cap {
        return None;
    }
    greedy_fill_upright_pockets(&tilted, &mut up, w_box, h_box, ov_tol);
    let total = tilted.len() + up.len();
    let excess = total as i32 - base_cap;
    if excess < 1 {
        return None;
    }
    let mut sqs = Vec::with_capacity(total);
    sqs.extend(tilted);
    sqs.extend(up);
    Some((sqs, excess))
}

/// Sub-Engine B: Synthesize & Periodically Resize Rectangular Band-Strip Gadgets.
/// Returns strictly zero-overlap Pareto-pruned `RectGadget`s ready for Fault-DP.
pub fn synthesize_band_strips(
    store: &[Option<(Packing, f64)>],
    bands_by_n: &[Vec<BandDesc>],
    stretch_synth: usize,
) -> Vec<RectGadget> {
    let t0 = Instant::now();
    let mut raw_exact: Vec<RectGadget> = Vec::new();
    let mut to_compact: Vec<(i32, f64, f64, usize, String, Vec<Square>)> = Vec::new(); // (excess, w_box, h_box, donor_n, tag, sqs)

    // 1. Donor-extracted & periodically resized strips
    let mut donor_work: Vec<(usize, BandDesc, Vec<Square>)> = Vec::new();
    for n in 100..=1000 {
        if let (Some((ref p, _)), Some(bs)) = (&store[n], bands_by_n.get(n)) {
            if let Some(b0) = bs.first() {
                if b0.total_tilted >= 28 && b0.med_lane_dev < 0.14 {
                    let (sqs, _) = shift_to_origin(p);
                    donor_work.push((n, b0.clone(), sqs));
                }
            }
        }
    }

    let donor_out: Vec<(Vec<RectGadget>, Vec<(i32, f64, f64, usize, String, Vec<Square>)>)> =
        donor_work
            .par_iter()
            .map(|(n, b0, sqs)| {
                let mut exact = Vec::new();
                let mut pending = Vec::new();
                let vertical_band = (b0.y1 - b0.y0) >= (b0.x1 - b0.x0);
                let bw = b0.x1 - b0.x0;
                let bh = b0.y1 - b0.y0;

                // Crop tight band + interior upright squares
                let crop: Vec<Square> = sqs
                    .iter()
                    .copied()
                    .filter(|s| {
                        let r = sq_half_ext(s.angle);
                        s.x - r >= b0.x0 - 0.02
                            && s.x + r <= b0.x1 + 0.02
                            && s.y - r >= b0.y0 - 0.02
                            && s.y + r <= b0.y1 + 0.02
                    })
                    .map(|s| Square {
                        x: s.x - b0.x0,
                        y: s.y - b0.y0,
                        angle: s.angle,
                    })
                    .collect();
                if crop.len() >= 16 {
                    if let Some(g) = normalize_gadget(&crop, *n, format!("bs_{}", n), true) {
                        if g.excess >= 1 {
                            exact.push(g);
                        }
                    }
                }

                // Periodically splice lanes: delta_m in {-4, -2, -1, +1, +2, +4}
                for dm in [-4isize, -2, -1, 1, 2, 4] {
                    let need = dm.unsigned_abs();
                    if b0.lanes.len() <= need + 3 {
                        continue;
                    }
                    let r_cut = b0.lanes.len() / 2;
                    if let Some(sp) = splice_band_lanes(b0, r_cut, dm) {
                        let (sx0, sy0, sx1, sy1) = bounding_box(&sp);
                        let w_new = sx1 - sx0;
                        let h_new = sy1 - sy0;
                        if w_new < 3.0 || h_new < 3.0 || w_new > 33.0 || h_new > 33.0 {
                            continue;
                        }
                        let shifted: Vec<Square> = sp
                            .into_iter()
                            .map(|s| Square {
                                x: s.x - sx0,
                                y: s.y - sy0,
                                angle: s.angle,
                            })
                            .collect();
                        let mut up = retile_dual_wall_upright(&shifted, w_new, h_new, vertical_band, 0.03);
                        greedy_fill_upright_pockets(&shifted, &mut up, w_new, h_new, 0.03);
                        let tot = shifted.len() + up.len();
                        let cap = (w_new.floor() as i32) * (h_new.floor() as i32);
                        let ex = tot as i32 - cap;
                        if ex >= 1 {
                            let mut all = Vec::with_capacity(tot);
                            all.extend(shifted);
                            all.extend(up);
                            if max_overlap(&all, 0.0) <= 0.0 {
                                if let Some(g) = normalize_gadget(&all, *n, format!("bss{:+}_{}", dm, n), false) {
                                    exact.push(g);
                                }
                            } else {
                                pending.push((ex, w_new, h_new, *n, format!("bss{:+}_{}", dm, n), all));
                            }
                        }
                    }
                }

                // Lane width +/-1
                for dw in [-1i8, 1i8] {
                    let rs = resize_band_width(b0, dw, true);
                    if rs.len() < 18 {
                        continue;
                    }
                    let (sx0, sy0, sx1, sy1) = bounding_box(&rs);
                    let w_new = (sx1 - sx0).max(bw - 1.5);
                    let h_new = (sy1 - sy0).max(bh - 1.5);
                    if w_new > 33.0 || h_new > 33.0 {
                        continue;
                    }
                    let shifted: Vec<Square> = rs
                        .into_iter()
                        .map(|s| Square {
                            x: s.x - sx0,
                            y: s.y - sy0,
                            angle: s.angle,
                        })
                        .collect();
                    let mut up = retile_dual_wall_upright(&shifted, w_new, h_new, vertical_band, 0.03);
                    greedy_fill_upright_pockets(&shifted, &mut up, w_new, h_new, 0.03);
                    let tot = shifted.len() + up.len();
                    let cap = (w_new.floor() as i32) * (h_new.floor() as i32);
                    let ex = tot as i32 - cap;
                    if ex >= 1 {
                        let mut all = Vec::with_capacity(tot);
                        all.extend(shifted);
                        all.extend(up);
                        if max_overlap(&all, 0.0) <= 0.0 {
                            if let Some(g) = normalize_gadget(&all, *n, format!("bsw{:+}_{}", dw, n), false) {
                                exact.push(g);
                            }
                        } else {
                            pending.push((ex, w_new, h_new, *n, format!("bsw{:+}_{}", dw, n), all));
                        }
                    }
                }

                (exact, pending)
            })
            .collect();

    for (ex, pend) in donor_out {
        raw_exact.extend(ex);
        to_compact.extend(pend);
    }

    // 2. Direct Parametric Flanked Slanted-Parallelogram Strip Constructor
    let w_ints: Vec<usize> = (7..=16).collect();
    let fracs = [0.49f64, 0.53, 0.62, 0.66, 0.70, 0.74, 0.78];
    let hs = [14.0f64, 18.0, 22.0, 26.0, 30.0];
    let thetas_deg = [18.0f64, 20.0, 22.0, 23.5, 25.0, 27.0, 29.0];
    let band_ws = [5.0f64, 7.0, 9.0, 10.5];
    let slants = [0.0f64, -0.25, -0.20, -0.15];

    let mut params = Vec::new();
    for &wi in &w_ints {
        for &bw in &band_ws {
            if bw > wi as f64 - 1.5 {
                continue;
            }
            for &f in &fracs {
                let w_box = wi as f64 + f;
                for &h_box in &hs {
                    for &td in &thetas_deg {
                        for &sl in &slants {
                            params.push((wi, w_box, h_box, td.to_radians(), bw, sl));
                        }
                    }
                }
            }
        }
    }

    let synth_out: Vec<(Option<RectGadget>, Option<(i32, f64, f64, usize, String, Vec<Square>)>)> =
        params
            .par_iter()
            .filter_map(|&(wi, w_box, h_box, th, bw, sl)| {
                let (sqs, ex) = build_parametric_strip(w_box, h_box, th, bw, sl, 0.03)?;
                if ex < 1 {
                    return None;
                }
                let tag = format!("ps_w{}_b{:.0}_h{:.0}_t{:.0}_s{:+.2}", wi, bw, h_box, th.to_degrees(), sl);
                if max_overlap(&sqs, 0.0) <= 0.0 {
                    let g = normalize_gadget(&sqs, 0, tag, false)?;
                    Some((Some(g), None))
                } else {
                    Some((None, Some((ex, w_box, h_box, 0, tag, sqs))))
                }
            })
            .collect();

    let mut synth_exact = 0usize;
    for (eg, pg) in synth_out {
        if let Some(g) = eg {
            synth_exact += 1;
            raw_exact.push(g);
        }
        if let Some(p) = pg {
            to_compact.push(p);
        }
    }

    // 3. Stratified rectangular Contact-LP compaction on top `stretch_synth` pending strips
    // Bucket by (floor(w), floor(h)/2) so every strip width/length gets representation
    to_compact.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.partial_cmp(&b.1).unwrap()));
    let mut selected = Vec::new();
    let mut bucket_cnt: std::collections::HashMap<(i32, i32), usize> = std::collections::HashMap::new();
    for item in to_compact {
        if selected.len() >= stretch_synth {
            break;
        }
        let bk = (item.1.floor() as i32, (item.2 / 2.0).floor() as i32);
        let c = bucket_cnt.entry(bk).or_insert(0);
        if *c < 16 {
            *c += 1;
            selected.push(item);
        }
    }

    let compacted_ok: Vec<RectGadget> = selected
        .par_iter()
        .filter_map(|(_ex, _wb, hb, donor_n, tag, sqs)| {
            let mut p = Packing {
                n: sqs.len(),
                squares: sqs.clone(),
            };
            if max_overlap(&p.squares, 0.0) > 0.03 {
                let mut lbfgs = Lbfgs::new(8);
                let l_e = (p.squares.len() as f64).sqrt() + 2.0;
                p = coarse_untangle(&p, &mut lbfgs, l_e.max(*hb), 90);
            }
            let mut ctx = HighsCtx::new();
            ctx.set_time_limit(1.0);
            let (sp, fw, fh) = slp_rect_compact_with_ctx(&mut ctx, &p, *hb, 1e-11, 12, 0.02, 1e-6)?;
            let g = normalize_gadget(&sp.squares, *donor_n, format!("{}_c", tag), true)?;
            if g.excess >= 1 && fw < 33.0 && fh < 33.0 {
                Some(g)
            } else {
                None
            }
        })
        .collect();

    let n_comp_ok = compacted_ok.len();
    raw_exact.extend(compacted_ok);
    let pruned = pareto_prune_gadgets(raw_exact);
    let high_ex = pruned.iter().filter(|g| g.excess >= 2).count();
    println!(
        "band-factory strip-synth: param_grid={} synth_exact={} rect_tried={} rect_ok={} pareto_synth={} (excess>=2: {}) dt={:.2}s",
        params.len(),
        synth_exact,
        selected.len(),
        n_comp_ok,
        pruned.len(),
        high_ex,
        t0.elapsed().as_secs_f64()
    );
    pruned
}

pub fn run_band_factory(
    store_dir: &Path,
    extra_csvs: Option<&Path>,
    target_ns: &[usize],
    near_margin: f64,
    top_k: usize,
    stretch_synth: usize,
    skip_whole: bool,
    skip_dp: bool,
    threads: usize,
    clearance: f64,
    out_jsonl: &Path,
) -> Result<(), String> {
    let t0 = Instant::now();
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build_global()
        .ok();

    let store = load_all_store(store_dir);
    let mut store_l = vec![f64::INFINITY; 1001];
    let mut bands_by_n: Vec<Vec<BandDesc>> = vec![Vec::new(); 1001];
    for n in 1..=1000usize {
        if let Some((ref p, l)) = store[n] {
            store_l[n] = l;
            if n >= 100 {
                bands_by_n[n] = extract_bands(p, n);
            }
        }
    }

    // Print diagnostics for key benchmark donors
    let mut clean_cnt = 0usize;
    for n in 100..=1000 {
        if let Some(b0) = bands_by_n[n].first() {
            if b0.total_tilted >= 30 && b0.med_lane_dev < 0.12 {
                clean_cnt += 1;
            }
        }
    }
    println!(
        "band-factory extract: clean_band_packings={} dt={:.2}s",
        clean_cnt,
        t0.elapsed().as_secs_f64()
    );
    for &dn in &[962usize, 973, 918, 744, 797, 914, 979] {
        if let Some(bs) = bands_by_n.get(dn) {
            let desc: Vec<String> = bs
                .iter()
                .map(|b| {
                    format!(
                        "{}{:.1}°({}sq,{}L,dev={:.3},q={}:[{:+.2},{:+.2}])",
                        if b.sign > 0 { "+" } else { "-" },
                        b.med_angle.to_degrees(),
                        b.total_tilted,
                        b.lanes.len(),
                        b.med_lane_dev,
                        b.period_q,
                        b.period_dx,
                        b.period_dy
                    )
                })
                .collect();
            println!("  donor n={:4} (L={:.5}): {}", dn, store_l[dn], desc.join(" + "));
        }
    }

    if !skip_whole {
        run_whole_band_surgery(&store, &store_l, &bands_by_n, target_ns, clearance, out_jsonl)?;
    }

    if !skip_dp {
        let synth_strips = synthesize_band_strips(&store, &bands_by_n, stretch_synth);
        crate::fault_dp::run_fault_dp_with_extra_gadgets(
            store_dir,
            extra_csvs,
            target_ns,
            near_margin,
            top_k,
            240,
            synth_strips,
            threads,
            out_jsonl,
        )?;
    }

    println!("band-factory total dt={:.2}s", t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_extract_bands_and_splice_n962() {
        let path = PathBuf::from("../solutions/best/n_0962.json");
        if !path.exists() {
            return;
        }
        let (p, _l) = Packing::load_store_json(&path).expect("load n_0962");
        let bands = extract_bands(&p, 962);
        assert!(!bands.is_empty(), "expected at least 1 band on n=962");
        let b0 = &bands[0];
        assert_eq!(b0.sign, 1, "expected positive tilt on n=962");
        assert!(
            b0.total_tilted >= 280 && b0.total_tilted <= 300,
            "unexpected tilted count: {}",
            b0.total_tilted
        );
        assert!(
            b0.lanes.len() >= 26 && b0.lanes.len() <= 34,
            "unexpected lane count: {}",
            b0.lanes.len()
        );
        let deg = b0.med_angle.to_degrees();
        assert!(deg > 21.0 && deg < 26.0, "unexpected angle: {}", deg);

        let spliced = splice_band_lanes(b0, b0.lanes.len() / 2, -4)
            .expect("periodic -4 lane splice should succeed");
        assert!(
            spliced.len() < b0.total_tilted && spliced.len() > b0.total_tilted - 60,
            "unexpected spliced count: {}",
            spliced.len()
        );
        let ov = max_overlap(&spliced, 0.0);
        assert!(ov < 0.25, "periodic splice overlap too large: {}", ov);

        // Dual-end reconstruction check on n=962
        let (p_shift, l962) = shift_to_origin(&p);
        let tilted962: Vec<Square> = p_shift
            .into_iter()
            .filter(|s| s.angle.abs() >= 5.0f64.to_radians())
            .collect();
        let up_rec = retile_dual_wall_upright(&tilted962, l962, l962, true, 0.02);
        let rec_tot = tilted962.len() + up_rec.len();
        eprintln!("n=962 dual-end recon: {} + {} = {}/962", tilted962.len(), up_rec.len(), rec_tot);
        assert!(rec_tot >= 960, "dual-end recon on n=962 too low: {}", rec_tot);

        // Periodic -4 splice -> n=730 @ L=27.498
        let sp730: Vec<Square> = splice_band_lanes(b0, 8, -4)
            .expect("splice -4 at r=8")
            .into_iter()
            .map(|s| Square { x: s.x - 1.0, y: s.y, angle: s.angle })
            .filter(|s| fits_in_rect(*s, 27.498, 27.498, -0.02))
            .collect();
        let up730 = retile_dual_wall_upright(&sp730, 27.498, 27.498, true, 0.05);
        let tot730 = sp730.len() + up730.len();
        eprintln!("n=962 splice(-4)->730 @ 27.498: {} + {} = {}/730", sp730.len(), up730.len(), tot730);
        assert!(tot730 >= 725, "splice(-4)->730 too low: {}", tot730);
    }
}
