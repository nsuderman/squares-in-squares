use crate::band_seeds::bipartite_mis;
use crate::closure::load_all_store;
use crate::dd_sat::center_packing;
use crate::geom::{bounding_box, max_overlap, measure_side, sat_overlap_exact};
use crate::hopper::find_top_voids;
use crate::lbfgs::Lbfgs;
use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use crate::polish::coarse_untangle;
use crate::slp::{slp_compact_with_ctx, slp_polish, HighsCtx};
use rayon::prelude::*;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::os::raw::c_int;
use std::path::Path;
use std::time::Instant;

/// Thread-local HiGHS MIP context (branch-and-bound, NOT ipm!).
pub struct HighsMipCtx {
    ptr: *mut c_void,
    inf: f64,
}

unsafe impl Send for HighsMipCtx {}

impl HighsMipCtx {
    pub fn new(time_limit_s: f64) -> Self {
        unsafe {
            let ptr = highs_sys::Highs_create();
            assert!(!ptr.is_null(), "Highs_create returned null");
            let inf = highs_sys::Highs_getInfinity(ptr);
            let opt_out = CString::new("output_flag").unwrap();
            let opt_thr = CString::new("threads").unwrap();
            let opt_par = CString::new("parallel").unwrap();
            let val_off = CString::new("off").unwrap();
            let opt_pre = CString::new("presolve").unwrap();
            let val_on = CString::new("on").unwrap();
            let opt_tl = CString::new("time_limit").unwrap();
            let opt_gap = CString::new("mip_rel_gap").unwrap();
            highs_sys::Highs_setBoolOptionValue(ptr, opt_out.as_ptr(), 0);
            highs_sys::Highs_setIntOptionValue(ptr, opt_thr.as_ptr(), 1);
            highs_sys::Highs_setStringOptionValue(ptr, opt_par.as_ptr(), val_off.as_ptr());
            highs_sys::Highs_setStringOptionValue(ptr, opt_pre.as_ptr(), val_on.as_ptr());
            highs_sys::Highs_setDoubleOptionValue(ptr, opt_tl.as_ptr(), time_limit_s.max(0.05));
            highs_sys::Highs_setDoubleOptionValue(ptr, opt_gap.as_ptr(), 0.0);
            Self { ptr, inf }
        }
    }

    pub fn set_time_limit(&mut self, secs: f64) {
        unsafe {
            let opt_tl = CString::new("time_limit").unwrap();
            highs_sys::Highs_setDoubleOptionValue(self.ptr, opt_tl.as_ptr(), secs.max(0.05));
        }
    }
}

impl Drop for HighsMipCtx {
    fn drop(&mut self) {
        unsafe {
            if !self.ptr.is_null() {
                highs_sys::Highs_destroy(self.ptr);
                self.ptr = std::ptr::null_mut();
            }
        }
    }
}

#[inline]
fn sq_half_ext(angle: f64) -> f64 {
    let (sa, ca) = angle.sin_cos();
    0.5 * (ca.abs() + sa.abs())
}

/// Exact 4-corner clique HiGHS MILP upright refill around fixed tilted squares `tilted` in `[0, l_box]^2`.
pub fn milp_upright_refill(
    ctx: &mut HighsMipCtx,
    tilted: &[Square],
    l_box: f64,
    ov_tol: f64,
) -> Vec<Square> {
    let k = (l_box + 1e-9).floor() as usize;
    let f = (l_box - k as f64).max(0.0);
    if k == 0 {
        return Vec::new();
    }
    let side_check = (1.0 - ov_tol).max(0.5);
    let cell = 1.5f64;
    let mut t_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(tilted.len());
    for (idx, t) in tilted.iter().enumerate() {
        let gx = (t.x / cell).floor() as i32;
        let gy = (t.y / cell).floor() as i32;
        t_grid.entry((gx, gy)).or_default().push(idx);
    }

    // Generate 4-corner anchored upright grid candidates: (i + 0.5 + ax*f, j + 0.5 + ay*f)
    let mut cands: Vec<(f64, f64)> = Vec::with_capacity(k * k * 2);
    let mut cand_map: Vec<i32> = vec![-1; k * k * 4];
    let has_shift = f >= 1e-5;
    let map_idx = |i: usize, j: usize, ax: usize, ay: usize| -> usize {
        ((i * k + j) << 2) | (ax << 1) | ay
    };

    for i in 0..k {
        for ax in 0..2usize {
            if ax == 1 && !has_shift {
                continue;
            }
            let ux = i as f64 + 0.5 + (ax as f64) * f;
            for j in 0..k {
                for ay in 0..2usize {
                    if ay == 1 && !has_shift {
                        continue;
                    }
                    let uy = j as f64 + 0.5 + (ay as f64) * f;
                    let u_sq = Square {
                        x: ux,
                        y: uy,
                        angle: 0.0,
                    };
                    let gx = (ux / cell).floor() as i32;
                    let gy = (uy / cell).floor() as i32;
                    let mut hit = false;
                    'check: for dx in -1..=1 {
                        for dy in -1..=1 {
                            if let Some(bucket) = t_grid.get(&(gx + dx, gy + dy)) {
                                for &ti in bucket {
                                    let t = tilted[ti];
                                    if (ux - t.x).abs() < 1.45 && (uy - t.y).abs() < 1.45 {
                                        if sat_overlap_exact(u_sq, t, side_check) > 0.0 {
                                            hit = true;
                                            break 'check;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !hit {
                        let cid = cands.len() as i32;
                        cands.push((ux, uy));
                        cand_map[map_idx(i, j, ax, ay)] = cid;
                    }
                }
            }
        }
    }

    let m = cands.len();
    if m == 0 {
        return Vec::new();
    }

    // Build exact 4-corner clique constraints in CSR (rowwise) format
    let mut a_start: Vec<c_int> = Vec::with_capacity(k * k * 4 + 1);
    let mut a_index: Vec<c_int> = Vec::with_capacity(m * 4);
    let mut a_value: Vec<f64> = Vec::with_capacity(m * 4);
    let mut push_clique = |keys: &[i32]| {
        let mut cnt = 0usize;
        for &cid in keys {
            if cid >= 0 {
                a_index.push(cid as c_int);
                a_value.push(1.0);
                cnt += 1;
            }
        }
        if cnt >= 2 {
            a_start.push((a_index.len() - cnt) as c_int);
        } else if cnt == 1 {
            a_index.pop();
            a_value.pop();
        }
    };

    for i in 0..k {
        for j in 0..k {
            // Type 0: same (i, j)
            push_clique(&[
                cand_map[map_idx(i, j, 0, 0)],
                cand_map[map_idx(i, j, 1, 0)],
                cand_map[map_idx(i, j, 0, 1)],
                cand_map[map_idx(i, j, 1, 1)],
            ]);
            // Type 1: x-bridge
            if i + 1 < k {
                push_clique(&[
                    cand_map[map_idx(i, j, 1, 0)],
                    cand_map[map_idx(i + 1, j, 0, 0)],
                    cand_map[map_idx(i, j, 1, 1)],
                    cand_map[map_idx(i + 1, j, 0, 1)],
                ]);
            }
            // Type 2: y-bridge
            if j + 1 < k {
                push_clique(&[
                    cand_map[map_idx(i, j, 0, 1)],
                    cand_map[map_idx(i, j + 1, 0, 0)],
                    cand_map[map_idx(i, j, 1, 1)],
                    cand_map[map_idx(i, j + 1, 1, 0)],
                ]);
            }
            // Type 3: diagonal bridge
            if i + 1 < k && j + 1 < k {
                push_clique(&[
                    cand_map[map_idx(i, j, 1, 1)],
                    cand_map[map_idx(i + 1, j, 0, 1)],
                    cand_map[map_idx(i, j + 1, 1, 0)],
                    cand_map[map_idx(i + 1, j + 1, 0, 0)],
                ]);
            }
        }
    }

    let num_row = a_start.len();
    if num_row == 0 {
        // Zero conflicts -> every candidate fits!
        return cands
            .into_iter()
            .map(|(x, y)| Square { x, y, angle: 0.0 })
            .collect();
    }
    a_start.push(a_index.len() as c_int);
    let col_cost = vec![1.0f64; m];
    let col_lower = vec![0.0f64; m];
    let col_upper = vec![1.0f64; m];
    let row_lower = vec![-ctx.inf; num_row];
    let row_upper = vec![1.0f64; num_row];
    let integrality = vec![highs_sys::kHighsVarTypeInteger; m];

    let mut col_val = vec![0.0f64; m];
    let ok = unsafe {
        highs_sys::Highs_clearModel(ctx.ptr);
        let st = highs_sys::Highs_passMip(
            ctx.ptr,
            m as c_int,
            num_row as c_int,
            a_index.len() as c_int,
            highs_sys::kHighsMatrixFormatRowwise,
            highs_sys::kHighsObjSenseMaximize,
            0.0,
            col_cost.as_ptr(),
            col_lower.as_ptr(),
            col_upper.as_ptr(),
            row_lower.as_ptr(),
            row_upper.as_ptr(),
            a_start.as_ptr(),
            a_index.as_ptr(),
            a_value.as_ptr(),
            integrality.as_ptr(),
        );
        if st == highs_sys::kHighsStatusError {
            false
        } else {
            let rst = highs_sys::Highs_run(ctx.ptr);
            if rst == highs_sys::kHighsStatusError {
                false
            } else {
                let mst = highs_sys::Highs_getModelStatus(ctx.ptr);
                if mst == highs_sys::kHighsModelStatusOptimal
                    || mst == highs_sys::kHighsModelStatusTimeLimit
                {
                    let mut col_dual = vec![0.0f64; m];
                    let mut row_val = vec![0.0f64; num_row];
                    let mut row_dual = vec![0.0f64; num_row];
                    let gst = highs_sys::Highs_getSolution(
                        ctx.ptr,
                        col_val.as_mut_ptr(),
                        col_dual.as_mut_ptr(),
                        row_val.as_mut_ptr(),
                        row_dual.as_mut_ptr(),
                    );
                    gst != highs_sys::kHighsStatusError
                } else {
                    false
                }
            }
        }
    };
    if !ok {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(m / 2);
    for (i, &(x, y)) in cands.iter().enumerate() {
        if col_val[i] > 0.5 {
            out.push(Square { x, y, angle: 0.0 });
        }
    }
    out
}

#[derive(Clone)]
struct HarvestedBand {
    donor_n: usize,
    donor_l: f64,
    donor_k: i32,
    donor_f: f64,
    mean_deg: f64,
    width: f64,
    is_diamond: bool,
    orig_sqs: Vec<Square>,  // exact coords in [0, donor_l]^2
    canon_sqs: Vec<Square>, // vertical left-wall bottom-anchored
    n_lanes: usize,
    dx_lane: f64,
    dy_lane: f64,
}

fn split_best_lanes(sqs: &[Square]) -> (Vec<Vec<Square>>, f64, f64) {
    if sqs.len() < 12 {
        return (Vec::new(), 0.0, 0.0);
    }
    let mean_a = sqs.iter().map(|s| s.angle).sum::<f64>() / sqs.len() as f64;
    let (sa, ca) = mean_a.sin_cos();
    let mut best_lanes: Vec<Vec<(f64, Square)>> = Vec::new();
    for use_v in [true, false] {
        let mut items: Vec<(f64, Square)> = sqs
            .iter()
            .copied()
            .map(|s| {
                let k = if use_v {
                    -s.x * sa + s.y * ca
                } else {
                    s.x * ca + s.y * sa
                };
                (k, s)
            })
            .collect();
        items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        let mut lanes: Vec<Vec<(f64, Square)>> = Vec::new();
        for it in items {
            if let Some(last) = lanes.last_mut() {
                if it.0 - last.last().unwrap().0 <= 0.45 {
                    last.push(it);
                    continue;
                }
            }
            lanes.push(vec![it]);
        }
        if lanes.len() > best_lanes.len() {
            best_lanes = lanes;
        }
    }
    if best_lanes.len() < 4 {
        return (Vec::new(), 0.0, 0.0);
    }
    let max_len = best_lanes.iter().map(|l| l.len()).max().unwrap_or(0);
    let mut dxs = Vec::new();
    let mut dys = Vec::new();
    for w in best_lanes.windows(2) {
        if w[0].len() + 1 >= max_len && w[1].len() + 1 >= max_len {
            let x0 = w[0].iter().map(|t| t.1.x).sum::<f64>() / w[0].len() as f64;
            let y0 = w[0].iter().map(|t| t.1.y).sum::<f64>() / w[0].len() as f64;
            let x1 = w[1].iter().map(|t| t.1.x).sum::<f64>() / w[1].len() as f64;
            let y1 = w[1].iter().map(|t| t.1.y).sum::<f64>() / w[1].len() as f64;
            dxs.push(x1 - x0);
            dys.push(y1 - y0);
        }
    }
    let (dx, dy) = if !dxs.is_empty() {
        dxs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        dys.sort_by(|a, b| a.partial_cmp(b).unwrap());
        (dxs[dxs.len() / 2], dys[dys.len() / 2])
    } else {
        (0.0, 0.0)
    };
    let out = best_lanes
        .into_iter()
        .map(|l| l.into_iter().map(|t| t.1).collect())
        .collect();
    (out, dx, dy)
}

fn extract_components_from_packing(n: usize, p: &Packing, dl: f64) -> Vec<HarvestedBand> {
    let (min_x, min_y, _, _) = bounding_box(&p.squares);
    let norm: Vec<Square> = p
        .squares
        .iter()
        .map(|s| Square {
            x: s.x - min_x,
            y: s.y - min_y,
            angle: normalize_angle(s.angle),
        })
        .collect();
    let dk = dl.floor() as i32;
    let df = dl - dk as f64;
    let mut out = Vec::new();

    for is_diamond in [false, true] {
        let min_sz = if is_diamond { 20usize } else { 25usize };
        let pool: Vec<Square> = norm
            .iter()
            .copied()
            .filter(|s| {
                let ad = s.angle.to_degrees().abs();
                if is_diamond {
                    ad >= 42.0
                } else {
                    ad > 3.0 && ad < 42.0
                }
            })
            .collect();
        if pool.len() < min_sz {
            continue;
        }
        let mut vis = vec![false; pool.len()];
        for start in 0..pool.len() {
            if vis[start] {
                continue;
            }
            let mut stack = vec![start];
            vis[start] = true;
            let mut comp = Vec::new();
            while let Some(u) = stack.pop() {
                let su = pool[u];
                comp.push(su);
                for v in 0..pool.len() {
                    if vis[v] {
                        continue;
                    }
                    let sv = pool[v];
                    let dx = su.x - sv.x;
                    let dy = su.y - sv.y;
                    if dx * dx + dy * dy < 2.50
                        && (is_diamond || (su.angle - sv.angle).to_degrees().abs() < 9.0)
                    {
                        vis[v] = true;
                        stack.push(v);
                    }
                }
            }
            if comp.len() < min_sz {
                continue;
            }
            let (lanes, dx_lane, dy_lane) = split_best_lanes(&comp);
            let mean_deg =
                comp.iter().map(|s| s.angle.to_degrees()).sum::<f64>() / comp.len() as f64;
            let (bx0, by0, bx1, by1) = bounding_box(&comp);
            let span_x = bx1 - bx0;
            let span_y = by1 - by0;
            // Canonical vertical left-wall bottom-anchored orientation (preserving wall clearance!)
            let mut canon = comp.clone();
            if span_x > span_y {
                for s in &mut canon {
                    let ox = s.x;
                    s.x = s.y;
                    s.y = ox;
                    s.angle = normalize_angle(-s.angle);
                }
            }
            let mx = canon.iter().map(|s| s.x).sum::<f64>() / canon.len() as f64;
            if mx > 0.5 * dl {
                for s in &mut canon {
                    s.x = dl - s.x;
                    s.angle = normalize_angle(-s.angle);
                }
            }
            let my = canon.iter().map(|s| s.y).sum::<f64>() / canon.len() as f64;
            if my > 0.5 * dl {
                for s in &mut canon {
                    s.y = dl - s.y;
                    s.angle = normalize_angle(-s.angle);
                }
            }
            let (cx0, _, cx1, _) = bounding_box(&canon);
            out.push(HarvestedBand {
                donor_n: n,
                donor_l: dl,
                donor_k: dk,
                donor_f: df,
                mean_deg,
                width: cx1 - cx0,
                is_diamond,
                orig_sqs: comp,
                canon_sqs: canon,
                n_lanes: lanes.len(),
                dx_lane,
                dy_lane,
            });
        }
    }
    out
}

fn harvest_band_library(store: &[Option<(Packing, f64)>]) -> (Vec<HarvestedBand>, Vec<Vec<HarvestedBand>>) {
    let mut by_donor: Vec<Vec<HarvestedBand>> = vec![Vec::new(); 1001];
    let mut all_canon: Vec<HarvestedBand> = Vec::new();
    for n in 15..=1000usize {
        if let Some((ref p, dl)) = store[n] {
            let comps = extract_components_from_packing(n, p, dl);
            if !comps.is_empty() {
                all_canon.extend(comps.iter().cloned());
                by_donor[n] = comps;
            }
        }
    }
    // Deduplicate canonical bands by (round(f*200), round(deg*2), round(width*10), len/5)
    let mut dedup: HashMap<(i32, i32, i32, usize), HarvestedBand> = HashMap::new();
    for b in all_canon {
        let key = (
            (b.donor_f * 200.0).round() as i32,
            (b.mean_deg * 2.0).round() as i32,
            (b.width * 10.0).round() as i32,
            b.orig_sqs.len() / 5,
        );
        let replace = dedup
            .get(&key)
            .map(|old| b.orig_sqs.len() > old.orig_sqs.len())
            .unwrap_or(true);
        if replace {
            dedup.insert(key, b);
        }
    }
    let mut canon_lib: Vec<HarvestedBand> = dedup.into_values().collect();
    canon_lib.sort_by(|a, b| b.orig_sqs.len().cmp(&a.orig_sqs.len()));
    (canon_lib, by_donor)
}

/// Copy (`q > 0`) or delete (`q < 0`) `|q|` interior full-length lanes along a band.
fn row_step_sqs(sqs: &[Square], q: i32) -> Vec<Square> {
    if q == 0 {
        return sqs.to_vec();
    }
    let (lanes, dx_lane, dy_lane) = split_best_lanes(sqs);
    if lanes.len() < q.unsigned_abs() as usize + 4 || (dx_lane.hypot(dy_lane) < 0.7) {
        return Vec::new();
    }
    let max_len = lanes.iter().map(|l| l.len()).max().unwrap_or(0);
    let full: Vec<usize> = lanes
        .iter()
        .enumerate()
        .filter_map(|(i, l)| if l.len() + 1 >= max_len { Some(i) } else { None })
        .collect();
    if full.len() < q.unsigned_abs() as usize + 2 {
        return Vec::new();
    }
    let mid = full[full.len() / 2];
    let shift_x = q as f64 * dx_lane;
    let shift_y = q as f64 * dy_lane;
    let mut out = Vec::with_capacity(sqs.len() + 60);
    if q < 0 {
        let dk = (-q) as usize;
        for (idx, l) in lanes.iter().enumerate() {
            if idx < mid {
                out.extend_from_slice(l);
            } else if idx >= mid + dk {
                for s in l {
                    out.push(Square {
                        x: s.x + shift_x,
                        y: s.y + shift_y,
                        angle: s.angle,
                    });
                }
            }
        }
    } else {
        for (idx, l) in lanes.iter().enumerate() {
            if idx <= mid {
                out.extend_from_slice(l);
            } else {
                for s in l {
                    out.push(Square {
                        x: s.x + shift_x,
                        y: s.y + shift_y,
                        angle: s.angle,
                    });
                }
            }
        }
        for t in 1..=q {
            let fx = (t as f64) * dx_lane;
            let fy = (t as f64) * dy_lane;
            for s in &lanes[mid] {
                out.push(Square {
                    x: s.x + fx,
                    y: s.y + fy,
                    angle: s.angle,
                });
            }
        }
    }
    if max_overlap(&out, 0.0) >= 0.04 {
        return Vec::new();
    }
    out
}

/// Resolve any overlap between two tilted sets `a` and `b` using exact Hopcroft-Karp Bipartite MIS.
fn resolve_pair_mis(a: &[Square], b: &[Square], ov_tol: f64) -> Vec<Square> {
    if a.is_empty() {
        return b.to_vec();
    }
    if b.is_empty() {
        return a.to_vec();
    }
    let side = 1.0 - ov_tol;
    let cell = 1.5f64;
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(b.len());
    for (j, s) in b.iter().enumerate() {
        grid.entry(((s.x / cell).floor() as i32, (s.y / cell).floor() as i32))
            .or_default()
            .push(j);
    }
    let mut adj = vec![Vec::new(); a.len()];
    let mut any_edge = false;
    for (i, sa) in a.iter().enumerate() {
        let gx = (sa.x / cell).floor() as i32;
        let gy = (sa.y / cell).floor() as i32;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = grid.get(&(gx + dx, gy + dy)) {
                    for &j in bucket {
                        let sb = b[j];
                        if (sa.x - sb.x).abs() < 1.48 && (sa.y - sb.y).abs() < 1.48 {
                            if sat_overlap_exact(*sa, sb, side) > 0.0 {
                                adj[i].push(j);
                                any_edge = true;
                            }
                        }
                    }
                }
            }
        }
    }
    if !any_edge {
        let mut out = Vec::with_capacity(a.len() + b.len());
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        return out;
    }
    let (ka, kb) = bipartite_mis(a.len(), b.len(), &adj);
    let mut out = Vec::with_capacity(ka.len() + kb.len());
    for i in ka {
        out.push(a[i]);
    }
    for j in kb {
        out.push(b[j]);
    }
    out
}

fn clip_to_box(sqs: &[Square], l_box: f64, tol: f64) -> Vec<Square> {
    sqs.iter()
        .copied()
        .filter_map(|mut s| {
            let r = sq_half_ext(s.angle);
            if s.x - r >= -tol
                && s.x + r <= l_box + tol
                && s.y - r >= -tol
                && s.y + r <= l_box + tol
            {
                s.x = s.x.clamp(r, (l_box - r).max(r));
                s.y = s.y.clamp(r, (l_box - r).max(r));
                Some(s)
            } else {
                None
            }
        })
        .collect()
}

fn apply_sym(sqs: &[Square], l_box: f64, sym: u8) -> Vec<Square> {
    sqs.iter()
        .map(|s| match sym {
            0 => Square {
                x: s.y,
                y: s.x,
                angle: normalize_angle(-s.angle),
            }, // diag_xy
            1 => Square {
                x: l_box - s.y,
                y: l_box - s.x,
                angle: normalize_angle(-s.angle),
            }, // anti_xy
            2 => Square {
                x: l_box - s.y,
                y: s.x,
                angle: normalize_angle(s.angle),
            }, // rot90
            _ => Square {
                x: s.y,
                y: l_box - s.x,
                angle: normalize_angle(s.angle),
            }, // rot270
        })
        .collect()
}

fn process_target_n(
    n: usize,
    cur_l: f64,
    canon_lib: &[HarvestedBand],
    by_donor: &[Vec<HarvestedBand>],
    ov_tol: f64,
    l_headroom: f64,
    max_milp: usize,
    clearance: f64,
) -> (usize, usize, usize, usize, Option<(f64, String, Packing)>, Option<(f64, String)>) {
    let l_try = cur_l + l_headroom;
    let k_tgt = l_try.floor() as i32;
    let f_tgt = l_try - k_tgt as f64;

    // Collect (priority_score, tag, tilted_squares) across all 4 operators
    let mut setups: Vec<(f64, String, Vec<Square>)> = Vec::new();
    let mut push_setup = |tag: String, tilted: Vec<Square>, prio: f64| {
        if tilted.len() >= 20 {
            setups.push((prio, tag, tilted));
        }
    };

    // Op 1 (rs1): Row-step 1-band donors keeping exact wall offset
    for dn in 15..=1000usize {
        let bands = &by_donor[dn];
        if bands.len() != 1 {
            continue;
        }
        let b = &bands[0];
        if (b.donor_f - f_tgt).abs() >= 0.055 {
            continue;
        }
        let q_base = k_tgt - b.donor_k;
        if q_base.abs() > 5 {
            continue;
        }
        for q in (q_base - 1)..=(q_base + 1) {
            if q.abs() > 5 || (dn == n && q == 0) {
                continue;
            }
            let stepped = row_step_sqs(&b.orig_sqs, q);
            if stepped.is_empty() {
                continue;
            }
            let clipped = clip_to_box(&stepped, l_try, 0.02);
            if clipped.len() < 25 {
                continue;
            }
            let prio = (clipped.len() as f64) * 0.02 - (b.donor_f - f_tgt).abs() * 100.0;
            push_setup(format!("rs1_{}_q{}", dn, q), clipped, prio);
        }
    }

    // Op 4 (rs2): Dual row-step on 2-band donors (1 <= |k_d - k_tgt| <= 4)
    for dn in 15..=1000usize {
        let bands = &by_donor[dn];
        if bands.len() < 2 {
            continue;
        }
        let b0 = &bands[0];
        if (b0.donor_f - f_tgt).abs() >= 0.055 {
            continue;
        }
        let q_base = k_tgt - b0.donor_k;
        if q_base.abs() < 1 || q_base.abs() > 4 {
            continue;
        }
        // Step the 2 largest bands
        let mut idxs: Vec<usize> = (0..bands.len()).collect();
        idxs.sort_by(|&a, &b| bands[b].orig_sqs.len().cmp(&bands[a].orig_sqs.len()));
        let ba = &bands[idxs[0]];
        let bb = &bands[idxs[1]];
        for q1 in [q_base - 1, q_base, q_base + 1] {
            if q1.abs() > 4 {
                continue;
            }
            let sa = row_step_sqs(&ba.orig_sqs, q1);
            if sa.is_empty() {
                continue;
            }
            let ca = clip_to_box(&sa, l_try, 0.02);
            for q2 in [q_base - 1, q_base, q_base + 1] {
                if q2.abs() > 4 || (q1 - q2).abs() > 1 {
                    continue;
                }
                let sb = row_step_sqs(&bb.orig_sqs, q2);
                if sb.is_empty() {
                    continue;
                }
                let cb = clip_to_box(&sb, l_try, 0.02);
                let comb = resolve_pair_mis(&ca, &cb, ov_tol);
                let prio = (comb.len() as f64) * 0.025 - (b0.donor_f - f_tgt).abs() * 100.0 + 1.5;
                push_setup(format!("rs2_{}_q{}_{}", dn, q1, q2), comb, prio);
            }
        }
    }

    // Op 2 (mir): Mirror-the-sharper-band from `cur` and top donors
    let mut mir_sources: Vec<&HarvestedBand> = by_donor[n].iter().collect();
    for b in canon_lib.iter() {
        if (b.donor_f - f_tgt).abs() < 0.050 && b.donor_l <= l_try + 3.0 && b.orig_sqs.len() >= 45 {
            mir_sources.push(b);
            if mir_sources.len() >= 28 {
                break;
            }
        }
    }
    for b in mir_sources {
        let q_lo = if b.donor_n == n { -1 } else { (k_tgt - b.donor_k - 1).max(-3) };
        let q_hi = if b.donor_n == n { 1 } else { (k_tgt - b.donor_k + 1).min(3) };
        for q in q_lo..=q_hi {
            let base_raw = if b.donor_n == n && q == 0 {
                b.orig_sqs.clone()
            } else {
                row_step_sqs(&b.orig_sqs, q)
            };
            if base_raw.is_empty() {
                continue;
            }
            let base = clip_to_box(&base_raw, l_try, 0.02);
            if base.len() < 35 {
                continue;
            }
            for sym in 0..4u8 {
                let s2 = clip_to_box(&apply_sym(&base, l_try, sym), l_try, 0.02);
                if s2.len() < 35 {
                    continue;
                }
                let comb = resolve_pair_mis(&base, &s2, ov_tol);
                if comb.len() < base.len() + 25 {
                    continue;
                }
                let prio = (comb.len() as f64) * 0.02 - (b.donor_f - f_tgt).abs() * 100.0
                    + if b.donor_n == n { 2.5 } else { 0.8 };
                push_setup(format!("mir_{}_q{}_s{}", b.donor_n, q, sym), comb, prio);
            }
        }
    }

    // Op 3 (graft): Cross-donor 2-band graft (wall-aligned vertical + horizontal / opposite corner)
    let good_b: Vec<&HarvestedBand> = canon_lib
        .iter()
        .filter(|b| {
            (b.donor_f - f_tgt).abs() < 0.050
                && b.donor_l <= l_try + 2.5
                && b.canon_sqs.len() >= 35
                && !b.is_diamond
        })
        .take(26)
        .collect();
    for i1 in 0..good_b.len() {
        let b1 = good_b[i1];
        let b1_in = clip_to_box(&b1.canon_sqs, l_try, 0.02);
        if b1_in.len() < 35 {
            continue;
        }
        for i2 in i1..good_b.len() {
            let b2 = good_b[i2];
            if b1.width + b2.width >= (k_tgt - 2) as f64 {
                continue;
            }
            for orient in 0..3u8 {
                let b2_raw: Vec<Square> = b2
                    .canon_sqs
                    .iter()
                    .map(|s| match orient {
                        0 => Square {
                            x: s.y,
                            y: s.x,
                            angle: normalize_angle(-s.angle),
                        }, // L_bot
                        1 => Square {
                            x: s.y,
                            y: l_try - s.x,
                            angle: normalize_angle(s.angle),
                        }, // L_top
                        _ => Square {
                            x: l_try - s.y,
                            y: l_try - s.x,
                            angle: normalize_angle(-s.angle),
                        }, // opp
                    })
                    .collect();
                let b2_in = clip_to_box(&b2_raw, l_try, 0.02);
                if b2_in.len() < 30 {
                    continue;
                }
                let comb = resolve_pair_mis(&b1_in, &b2_in, ov_tol);
                if comb.len() < b1_in.len() + 20 {
                    continue;
                }
                let oname = match orient {
                    0 => "Lb",
                    1 => "Lt",
                    _ => "op",
                };
                let prio = (comb.len() as f64) * 0.018
                    - ((b1.donor_f - f_tgt).abs() + (b2.donor_f - f_tgt).abs()) * 60.0;
                push_setup(format!("gr_{}_{}_{}", b1.donor_n, b2.donor_n, oname), comb, prio);
            }
        }
    }

    // Deduplicate setups by (tag prefix + tilted len) and sort descending by priority
    setups.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    setups.truncate(max_milp);
    let milps_run = setups.len();

    // Run HiGHS 4-corner clique MILP upright refill on each setup
    let mut ctx = HighsMipCtx::new(0.45);
    let mut hits_ge_n = 0usize;
    let mut hits_n_minus_1 = 0usize;
    let mut slp_cands: Vec<(usize, f64, String, Packing)> = Vec::new();

    for (_, tag, tilted) in setups {
        let u = milp_upright_refill(&mut ctx, &tilted, l_try, ov_tol);
        let tot = tilted.len() + u.len();
        if tot >= n {
            hits_ge_n += 1;
            let need_u = n - tilted.len();
            let mut sqs = Vec::with_capacity(n);
            sqs.extend_from_slice(&tilted);
            // Trim excess upright squares farthest from (0,0) or highest-overlap
            let mut u_keep = u;
            if u_keep.len() > need_u {
                u_keep.sort_by(|a, b| (a.x + a.y).partial_cmp(&(b.x + b.y)).unwrap());
                u_keep.truncate(need_u);
            }
            sqs.extend(u_keep);
            let ov0 = max_overlap(&sqs, 0.0);
            slp_cands.push((tot, ov0, tag, Packing { n, squares: sqs }));
        } else if tot + 1 == n {
            hits_n_minus_1 += 1;
            let mut sqs = Vec::with_capacity(n);
            sqs.extend_from_slice(&tilted);
            sqs.extend(u);
            let mut p_tmp = Packing { n: tot, squares: sqs };
            center_packing(&mut p_tmp);
            let voids = find_top_voids(&p_tmp, l_try, 0.25, 2);
            if let Some(&(_d, vx, vy)) = voids.first() {
                p_tmp.squares.push(Square {
                    x: vx,
                    y: vy,
                    angle: 0.0,
                });
                p_tmp.n = n;
                let ov0 = max_overlap(&p_tmp.squares, 0.0);
                slp_cands.push((tot, ov0, format!("{}_vi", tag), p_tmp));
            }
        }
    }

    // Sort best MILP hits (highest tot, then lowest ov0) and SLP-compact top 16
    slp_cands.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.partial_cmp(&b.1).unwrap())
    });
    slp_cands.truncate(16);

    let mut best_win: Option<(f64, String, Packing)> = None;
    let mut best_any: Option<(f64, String)> = None;
    if !slp_cands.is_empty() {
        let mut slp_ctx = HighsCtx::new();
        slp_ctx.set_time_limit(6.0);
        let mut lbfgs = Lbfgs::new(10);
        let clr = clearance.max(1.5e-13);

        for (_, ov0, tag, mut p) in slp_cands {
            center_packing(&mut p);
            let l_est = measure_side(&p);
            let res = if ov0 <= 0.005 {
                slp_compact_with_ctx(&mut slp_ctx, &p, clr, 28, 0.008, 1e-11).or_else(|| {
                    let c1 = coarse_untangle(&p, &mut lbfgs, l_est + 0.015, 220);
                    slp_compact_with_ctx(&mut slp_ctx, &c1, clr, 24, 0.012, 1e-11)
                })
            } else {
                let c1 = coarse_untangle(&p, &mut lbfgs, l_est + 0.015, 220);
                slp_compact_with_ctx(&mut slp_ctx, &c1, clr, 24, 0.012, 1e-11).or_else(|| {
                    let c2 = coarse_untangle(&p, &mut lbfgs, l_est + 0.032, 280);
                    slp_compact_with_ctx(&mut slp_ctx, &c2, clr, 24, 0.018, 1e-11)
                })
            };
            let Some(mut r) = res else {
                continue;
            };
            if r.l_side < cur_l + 2e-3 {
                if let Some(p2) = slp_polish(&r.packing, clr) {
                    if p2.l_side < r.l_side {
                        r = p2;
                    }
                }
            }
            if best_any.as_ref().map(|b| r.l_side < b.0).unwrap_or(true) {
                best_any = Some((r.l_side, tag.clone()));
            }
            if r.l_side < cur_l - 1e-11 {
                if best_win.as_ref().map(|b| r.l_side < b.0).unwrap_or(true) {
                    best_win = Some((r.l_side, tag, r.packing));
                }
            }
        }
    }

    (n, milps_run, hits_ge_n, hits_n_minus_1, best_win, best_any)
}

pub fn run_graft_milp(
    store_dir: &Path,
    target_ns: &[usize],
    ov_tol: f64,
    l_headroom: f64,
    max_milp_per_n: usize,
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
    let (canon_lib, by_donor) = harvest_band_library(&store);
    let donors_with_bands = by_donor.iter().filter(|v| !v.is_empty()).count();
    println!(
        "graft-milp harvested {} canonical bands from {} store donors in {:.2}s",
        canon_lib.len(),
        donors_with_bands,
        t0.elapsed().as_secs_f64()
    );

    let valid_ns: Vec<(usize, f64)> = target_ns
        .iter()
        .copied()
        .filter_map(|n| store[n].as_ref().map(|(_, l)| (n, *l)))
        .collect();

    let results: Vec<_> = valid_ns
        .par_iter()
        .map(|&(n, cur_l)| {
            let res = process_target_n(
                n,
                cur_l,
                &canon_lib,
                &by_donor,
                ov_tol,
                l_headroom,
                max_milp_per_n,
                clearance,
            );
            (cur_l, res)
        })
        .collect();

    let mut total_wins = 0usize;
    let mut total_milps = 0usize;
    let mut total_hits = 0usize;
    let mut sorted_res = results;
    sorted_res.sort_by_key(|(_, r)| r.0);

    for (cur_l, (n, milps, h_ge, h_m1, win, best_any)) in sorted_res {
        total_milps += milps;
        total_hits += h_ge;
        let any_s = match best_any {
            Some((bl, ref tag)) => format!("{:.6}({:+.3e},{})", bl, bl - cur_l, tag),
            None => "-".to_string(),
        };
        if let Some((wl, tag, p)) = win {
            total_wins += 1;
            let cand = p.to_candidate_record_verbatim(&format!("gm_{}", tag));
            append_candidate_jsonl(out_jsonl, &cand)?;
            println!(
                "[graft-milp WIN n={:4}] {:.8} -> {:.8} (delta={:+.3e}) via {} | milps={} hits={}/{}m1",
                n,
                cur_l,
                wl,
                wl - cur_l,
                tag,
                milps,
                h_ge,
                h_m1
            );
        } else {
            println!(
                "[graft-milp     n={:4}] cur={:.6} | milps={:3} hits={:2}/{}m1 | best_slp={}",
                n, cur_l, milps, h_ge, h_m1, any_s
            );
        }
    }
    println!(
        "graft-milp DONE: targets={} milps={} hits_ge_n={} wins={} dt={:.2}s",
        valid_ns.len(),
        total_milps,
        total_hits,
        total_wins,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_milp_upright_refill_onboard() {
        let store_dir = Path::new("../solutions/best");
        if !store_dir.join("n_0688.json").exists() {
            return;
        }
        let mut ctx = HighsMipCtx::new(2.0);
        let t0 = Instant::now();
        for &(n, min_expected) in &[(688usize, 683usize), (744usize, 741usize), (918usize, 915usize)] {
            let (p, l) = Packing::load_from_store_dir(store_dir, n).unwrap();
            let (min_x, min_y, _, _) = bounding_box(&p.squares);
            let tilted: Vec<Square> = p
                .squares
                .iter()
                .filter_map(|s| {
                    let a = normalize_angle(s.angle);
                    if a.to_degrees().abs() > 2.0 {
                        Some(Square {
                            x: s.x - min_x,
                            y: s.y - min_y,
                            angle: a,
                        })
                    } else {
                        None
                    }
                })
                .collect();
            let u = milp_upright_refill(&mut ctx, &tilted, l, 0.002);
            // Verify zero upright-upright overlap!
            let ov_uu = max_overlap(&u, 0.0);
            assert!(ov_uu <= 1e-12, "n={} upright overlap={}", n, ov_uu);
            let tot = tilted.len() + u.len();
            assert!(
                tot >= min_expected,
                "n={}: expected >= {}, got {} (T={}, U={})",
                n,
                min_expected,
                tot,
                tilted.len(),
                u.len()
            );
        }
        let dt = t0.elapsed().as_secs_f64();
        assert!(dt < 2.0, "MILP refill too slow: {:.3}s", dt);
    }
}
