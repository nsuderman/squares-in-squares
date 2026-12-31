use crate::closure::load_all_store;
use crate::dd_sat::center_packing;
use crate::geom::{bounding_box, max_overlap, measure_side, sat_overlap_exact, EnergyParams};
use crate::hopper::find_top_voids;
use crate::lbfgs::Lbfgs;
use crate::model::{append_candidate_jsonl, Packing, Square};
use crate::slp::{slp_compact_with_ctx, HighsCtx};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone)]
struct Donor {
    src_n: usize,
    src_l: f64,
    src_f: f64,
    dk: i32, // k_tgt - k_src (<0 => shrink/down, >0 => grow/up)
    d_src: i32,
    squares: Vec<Square>, // normalized to [0, src_l]^2
}

#[derive(Clone)]
struct RawCand {
    op: &'static str, // "down" or "up"
    src_n: usize,
    step: usize,
    xc: f64,
    yc: f64,
    src_l: f64,
    raw_cnt: usize,
    score: f64,
    squares: Vec<Square>,
}

#[derive(Clone)]
struct RelaxCand {
    op: &'static str,
    src_n: usize,
    step: usize,
    raw_cnt: usize,
    squares: Vec<Square>,
}

#[inline]
fn square_r(angle: f64) -> f64 {
    let (sa, ca) = angle.sin_cos();
    0.5 * (ca.abs() + sa.abs())
}

#[inline]
fn lin_grid(lo: f64, hi: f64, count: usize) -> Vec<f64> {
    if count == 0 {
        return Vec::new();
    }
    if count == 1 || hi <= lo {
        return vec![0.5 * (lo + hi)];
    }
    let step = (hi - lo) / (count - 1) as f64;
    (0..count).map(|i| lo + i as f64 * step).collect()
}

/// Auto-discover high-value donor packings in the same or neighboring `d = n - k^2` family.
fn discover_donors(
    store: &[Option<(Packing, f64)>],
    n: usize,
    cur_l: f64,
) -> (Vec<Donor>, Vec<Donor>) {
    let k_tgt = cur_l.floor() as usize;
    let cur_f = cur_l - k_tgt as f64;
    let d_tgt = n as i32 - (k_tgt as i32 * k_tgt as i32);

    let mut down_donors: Vec<Donor> = Vec::new();
    let mut up_donors: Vec<Donor> = Vec::new();

    for src_n in 50..=1000usize {
        if src_n == n {
            continue;
        }
        let (pk, src_l) = match store.get(src_n).and_then(|o| o.as_ref()) {
            Some(v) => v,
            None => continue,
        };
        let src_l = *src_l;
        if src_l < 4.0 || pk.squares.is_empty() {
            continue;
        }
        let k_src = src_l.floor() as usize;
        let src_f = src_l - k_src as f64;
        let d_src = src_n as i32 - (k_src as i32 * k_src as i32);
        let dk = k_tgt as i32 - k_src as i32;
        let f_diff = src_f - cur_f;

        let keep = if (dk == -2 || dk == -1)
            && d_src >= d_tgt - 1
            && d_src <= d_tgt + 4
            && f_diff <= 0.012
        {
            true
        } else if dk == -3 && d_src >= d_tgt - 1 && d_src <= d_tgt + 4 && f_diff <= -0.008 {
            true
        } else if (dk == 1 || dk == 2)
            && d_src >= d_tgt - 2
            && d_src <= d_tgt + 3
            && f_diff <= 0.012
        {
            true
        } else if dk == 3 && d_src >= d_tgt - 2 && d_src <= d_tgt + 3 && f_diff <= -0.008 {
            true
        } else {
            false
        };
        if !keep {
            continue;
        }

        let (min_x, min_y, _, _) = bounding_box(&pk.squares);
        let norm_sq: Vec<Square> = pk
            .squares
            .iter()
            .map(|s| Square {
                x: s.x - min_x,
                y: s.y - min_y,
                angle: s.angle,
            })
            .collect();

        let donor = Donor {
            src_n,
            src_l,
            src_f,
            dk,
            d_src,
            squares: norm_sq,
        };
        if dk < 0 {
            down_donors.push(donor);
        } else {
            up_donors.push(donor);
        }
    }

    let cmp = |a: &Donor, b: &Donor| {
        let a_tight = (a.d_src - d_tgt).abs() <= 2;
        let b_tight = (b.d_src - d_tgt).abs() <= 2;
        let fa = a.src_f - cur_f;
        let fb = b.src_f - cur_f;
        b_tight
            .cmp(&a_tight)
            .then_with(|| (a.d_src - d_tgt).abs().cmp(&(b.d_src - d_tgt).abs()))
            .then_with(|| fa.partial_cmp(&fb).unwrap_or(std::cmp::Ordering::Equal))
            .then_with(|| a.dk.abs().cmp(&b.dk.abs()))
    };
    down_donors.sort_by(cmp);
    up_donors.sort_by(cmp);
    down_donors.truncate(10);
    up_donors.truncate(10);
    (down_donors, up_donors)
}

/// Fast seam-local overlap check: returns (max_ov, sum_ov) for pairs with at least one square near a cut line.
fn local_seam_overlap(squares: &[Square], x_cuts: &[f64], y_cuts: &[f64], band: f64) -> (f64, f64) {
    let m = squares.len();
    let mut is_near = vec![false; m];
    let mut near_idx: Vec<usize> = Vec::new();
    for (i, s) in squares.iter().enumerate() {
        let near = x_cuts.iter().any(|&xc| (s.x - xc).abs() <= band)
            || y_cuts.iter().any(|&yc| (s.y - yc).abs() <= band);
        if near {
            is_near[i] = true;
            near_idx.push(i);
        }
    }
    let mut max_ov = 0.0f64;
    let mut sum_ov = 0.0f64;
    for &i in &near_idx {
        let a = squares[i];
        for j in 0..m {
            if i == j || (is_near[j] && j < i) {
                continue;
            }
            let b = squares[j];
            if (a.x - b.x).abs() < 1.45 && (a.y - b.y).abs() < 1.45 {
                let ov = sat_overlap_exact(a, b, 1.0);
                if ov > 0.0 {
                    if ov > max_ov {
                        max_ov = ov;
                    }
                    sum_ov += ov;
                }
            }
        }
    }
    (max_ov, sum_ov)
}

fn dedup_squares(squares: Vec<Square>, min_dist: f64) -> Vec<Square> {
    let min_d2 = min_dist * min_dist;
    let cell = min_dist.max(0.25) * 2.0;
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(squares.len());
    let mut out: Vec<Square> = Vec::with_capacity(squares.len());
    for s in squares {
        let gx = (s.x / cell).floor() as i32;
        let gy = (s.y / cell).floor() as i32;
        let mut dup = false;
        'outer: for ox in -1..=1 {
            for oy in -1..=1 {
                if let Some(bkt) = grid.get(&(gx + ox, gy + oy)) {
                    for &idx in bkt {
                        let o = out[idx];
                        let dx = s.x - o.x;
                        let dy = s.y - o.y;
                        if dx * dx + dy * dy < min_d2 {
                            dup = true;
                            break 'outer;
                        }
                    }
                }
            }
        }
        if !dup {
            let idx = out.len();
            out.push(s);
            grid.entry((gx, gy)).or_default().push(idx);
        }
    }
    out
}

#[inline]
fn split_and_clone_once(squares: &[Square], xc: f64, yc: f64, wx: f64, wy: f64) -> Vec<Square> {
    let mut out = Vec::with_capacity(squares.len() + squares.len() / 5 + 8);
    let x_lo = xc - wx;
    let y_lo = yc - wy;

    for &s in squares {
        // Shifted original
        let sx = if s.x >= xc { s.x + 1.0 } else { s.x };
        let sy = if s.y >= yc { s.y + 1.0 } else { s.y };
        out.push(Square {
            x: sx,
            y: sy,
            angle: s.angle,
        });

        let in_x = s.x >= x_lo && s.x < xc;
        let in_y = s.y >= y_lo && s.y < yc;

        // X-strip clone
        if in_x {
            out.push(Square {
                x: s.x + 1.0,
                y: sy,
                angle: s.angle,
            });
        }
        // Y-strip clone
        if in_y {
            out.push(Square {
                x: sx,
                y: s.y + 1.0,
                angle: s.angle,
            });
        }
        // Corner patch clone
        if in_x && in_y {
            out.push(Square {
                x: s.x + 1.0,
                y: s.y + 1.0,
                angle: s.angle,
            });
        }
    }
    dedup_squares(out, 0.25)
}

#[inline]
fn cand_score(
    n: usize,
    raw_cnt: usize,
    max_seam_ov: f64,
    sum_seam_ov: f64,
    k_tgt: usize,
    src_f: f64,
    cur_f: f64,
) -> f64 {
    let deficit = (n as i32 - raw_cnt as i32).max(0) as f64;
    let surplus = (raw_cnt as i32 - n as i32).max(0) as f64;
    deficit * 10.0
        + surplus * 0.30
        + max_seam_ov * 2.5
        + (sum_seam_ov / (k_tgt as f64).max(1.0)) * 0.8
        + (src_f - cur_f).clamp(-0.06, 0.04) * 3.0
}

/// Operator A: Swept-width interior cross-cut shrink (`k_src -> k_tgt`, `s = k_src - k_tgt in {1, 2, 3}`).
fn generate_shrink_cands(donor: &Donor, n: usize, k_tgt: usize, cur_f: f64) -> Vec<RawCand> {
    let s = (-donor.dk) as usize;
    if s == 0 || donor.src_l < 4.0 + s as f64 {
        return Vec::new();
    }
    let cnt_lo = n.saturating_sub(1);
    let cnt_hi = n + 4;
    let mut out: Vec<RawCand> = Vec::new();

    if s == 1 {
        let xcs = lin_grid(0.8, donor.src_l - 1.8, 18);
        let ycs = lin_grid(0.8, donor.src_l - 1.8, 18);
        let widths: [(f64, f64); 10] = [
            (1.00, 1.00),
            (0.92, 0.92),
            (0.84, 0.84),
            (0.76, 0.76),
            (1.00, 0.90),
            (0.90, 1.00),
            (1.00, 0.82),
            (0.82, 1.00),
            (1.00, 0.74),
            (0.74, 1.00),
        ];
        let mut buf: Vec<Square> = Vec::with_capacity(donor.squares.len());
        for &xc in &xcs {
            for &yc in &ycs {
                for &(wx, wy) in &widths {
                    buf.clear();
                    let x_hi = xc + wx;
                    let y_hi = yc + wy;
                    for &sq in &donor.squares {
                        if (sq.x >= xc && sq.x < x_hi) || (sq.y >= yc && sq.y < y_hi) {
                            continue;
                        }
                        buf.push(Square {
                            x: if sq.x >= x_hi { sq.x - 1.0 } else { sq.x },
                            y: if sq.y >= y_hi { sq.y - 1.0 } else { sq.y },
                            angle: sq.angle,
                        });
                    }
                    let cnt = buf.len();
                    if cnt < cnt_lo || cnt > cnt_hi {
                        continue;
                    }
                    let (max_ov, sum_ov) = local_seam_overlap(&buf, &[xc], &[yc], 1.6);
                    if max_ov > 0.38 {
                        continue;
                    }
                    out.push(RawCand {
                        op: "down",
                        src_n: donor.src_n,
                        step: s,
                        xc,
                        yc,
                        src_l: donor.src_l,
                        raw_cnt: cnt,
                        score: cand_score(n, cnt, max_ov, sum_ov, k_tgt, donor.src_f, cur_f),
                        squares: buf.clone(),
                    });
                }
            }
        }
    } else {
        // Mode 1: Single thick cross-cut of width w_frac * s
        let xcs = lin_grid(0.8, donor.src_l - 0.8 - s as f64, 12);
        let ycs = lin_grid(0.8, donor.src_l - 0.8 - s as f64, 12);
        let w_fracs: [f64; 4] = [1.00, 0.92, 0.84, 0.76];
        let mut buf: Vec<Square> = Vec::with_capacity(donor.squares.len());
        let sf = s as f64;
        for &xc in &xcs {
            for &yc in &ycs {
                for &wf in &w_fracs {
                    let wx = wf * sf;
                    let wy = wf * sf;
                    let x_hi = xc + wx;
                    let y_hi = yc + wy;
                    buf.clear();
                    for &sq in &donor.squares {
                        if (sq.x >= xc && sq.x < x_hi) || (sq.y >= yc && sq.y < y_hi) {
                            continue;
                        }
                        buf.push(Square {
                            x: if sq.x >= x_hi { sq.x - sf } else { sq.x },
                            y: if sq.y >= y_hi { sq.y - sf } else { sq.y },
                            angle: sq.angle,
                        });
                    }
                    let cnt = buf.len();
                    if cnt < cnt_lo || cnt > cnt_hi {
                        continue;
                    }
                    let (max_ov, sum_ov) = local_seam_overlap(&buf, &[xc], &[yc], 1.6);
                    if max_ov > 0.38 {
                        continue;
                    }
                    out.push(RawCand {
                        op: "down",
                        src_n: donor.src_n,
                        step: s,
                        xc,
                        yc,
                        src_l: donor.src_l,
                        raw_cnt: cnt,
                        score: cand_score(n, cnt, max_ov, sum_ov, k_tgt, donor.src_f, cur_f),
                        squares: buf.clone(),
                    });
                }
            }
        }

        // Mode 2: Spaced s-strip cuts
        let stride = (donor.src_l - 2.0) / (sf + 0.5);
        let x0_hi = (donor.src_l - 1.8 - (s - 1) as f64 * stride).max(0.9);
        let x0s = lin_grid(0.8, x0_hi, 10);
        let y0s = lin_grid(0.8, x0_hi, 10);
        let sw_fracs: [f64; 3] = [1.00, 0.90, 0.82];
        let mut x_cuts = Vec::with_capacity(s);
        let mut y_cuts = Vec::with_capacity(s);
        let mut x_seams = Vec::with_capacity(s);
        let mut y_seams = Vec::with_capacity(s);
        for &x0 in &x0s {
            for &y0 in &y0s {
                x_cuts.clear();
                y_cuts.clear();
                x_seams.clear();
                y_seams.clear();
                for i in 0..s {
                    let xi = x0 + i as f64 * stride;
                    let yi = y0 + i as f64 * stride;
                    x_cuts.push(xi);
                    y_cuts.push(yi);
                    x_seams.push(xi - i as f64);
                    y_seams.push(yi - i as f64);
                }
                for &wf in &sw_fracs {
                    buf.clear();
                    for &sq in &donor.squares {
                        let mut drop = false;
                        let mut sx = 0usize;
                        for &xi in &x_cuts {
                            if sq.x >= xi && sq.x < xi + wf {
                                drop = true;
                                break;
                            }
                            if sq.x >= xi + wf {
                                sx += 1;
                            }
                        }
                        if drop {
                            continue;
                        }
                        let mut sy = 0usize;
                        for &yi in &y_cuts {
                            if sq.y >= yi && sq.y < yi + wf {
                                drop = true;
                                break;
                            }
                            if sq.y >= yi + wf {
                                sy += 1;
                            }
                        }
                        if drop {
                            continue;
                        }
                        buf.push(Square {
                            x: sq.x - sx as f64,
                            y: sq.y - sy as f64,
                            angle: sq.angle,
                        });
                    }
                    let cnt = buf.len();
                    if cnt < cnt_lo || cnt > cnt_hi {
                        continue;
                    }
                    let (max_ov, sum_ov) = local_seam_overlap(&buf, &x_seams, &y_seams, 1.6);
                    if max_ov > 0.38 {
                        continue;
                    }
                    out.push(RawCand {
                        op: "down",
                        src_n: donor.src_n,
                        step: s,
                        xc: x0,
                        yc: y0,
                        src_l: donor.src_l,
                        raw_cnt: cnt,
                        score: cand_score(n, cnt, max_ov, sum_ov, k_tgt, donor.src_f, cur_f),
                        squares: buf.clone(),
                    });
                }
            }
        }
    }

    out
}

/// Operator B: Swept-width interior split-and-clone grow (`k_src -> k_tgt`, `s = k_tgt - k_src in {1, 2, 3}`).
fn generate_grow_cands(donor: &Donor, n: usize, k_tgt: usize, cur_f: f64) -> Vec<RawCand> {
    let s = donor.dk as usize;
    if s == 0 || donor.src_l < 4.0 {
        return Vec::new();
    }
    let cnt_lo = n.saturating_sub(1);
    let cnt_hi = n + 5;
    let mut out: Vec<RawCand> = Vec::new();

    if s == 1 {
        let xcs = lin_grid(1.4, donor.src_l - 1.4, 18);
        let ycs = lin_grid(1.4, donor.src_l - 1.4, 18);
        let widths: [(f64, f64); 11] = [
            (0.94, 0.94),
            (1.00, 1.00),
            (1.06, 1.06),
            (1.12, 1.12),
            (1.18, 1.18),
            (1.00, 1.08),
            (1.08, 1.00),
            (1.00, 1.16),
            (1.16, 1.00),
            (1.00, 1.24),
            (1.24, 1.00),
        ];
        for &xc in &xcs {
            for &yc in &ycs {
                for &(wx, wy) in &widths {
                    let sq = split_and_clone_once(&donor.squares, xc, yc, wx, wy);
                    let cnt = sq.len();
                    if cnt < cnt_lo || cnt > cnt_hi {
                        continue;
                    }
                    let (max_ov, sum_ov) = local_seam_overlap(&sq, &[xc, xc + 1.0], &[yc, yc + 1.0], 1.6);
                    if max_ov > 0.42 {
                        continue;
                    }
                    out.push(RawCand {
                        op: "up",
                        src_n: donor.src_n,
                        step: s,
                        xc,
                        yc,
                        src_l: donor.src_l,
                        raw_cnt: cnt,
                        score: cand_score(n, cnt, max_ov, sum_ov, k_tgt, donor.src_f, cur_f),
                        squares: sq,
                    });
                }
            }
        }
    } else {
        // Spaced s-step iterative split-and-clone
        let stride = (donor.src_l - 2.8) / (s as f64 + 0.5);
        let x0_hi = (donor.src_l - 1.4 - (s - 1) as f64 * stride).max(1.5);
        let x0s = lin_grid(1.4, x0_hi, 10);
        let y0s = lin_grid(1.4, x0_hi, 10);
        let w_fracs: [f64; 3] = [1.00, 1.08, 1.16];
        let mut x_seams = Vec::with_capacity(s * 2);
        let mut y_seams = Vec::with_capacity(s * 2);
        for &x0 in &x0s {
            for &y0 in &y0s {
                for &wf in &w_fracs {
                    let mut sq = donor.squares.clone();
                    x_seams.clear();
                    y_seams.clear();
                    for i in 0..s {
                        let xc = x0 + i as f64 * stride + i as f64;
                        let yc = y0 + i as f64 * stride + i as f64;
                        sq = split_and_clone_once(&sq, xc, yc, wf, wf);
                        x_seams.push(xc);
                        x_seams.push(xc + 1.0);
                        y_seams.push(yc);
                        y_seams.push(yc + 1.0);
                    }
                    let cnt = sq.len();
                    if cnt < cnt_lo || cnt > cnt_hi {
                        continue;
                    }
                    let (max_ov, sum_ov) = local_seam_overlap(&sq, &x_seams, &y_seams, 1.6);
                    if max_ov > 0.42 {
                        continue;
                    }
                    out.push(RawCand {
                        op: "up",
                        src_n: donor.src_n,
                        step: s,
                        xc: x0,
                        yc: y0,
                        src_l: donor.src_l,
                        raw_cnt: cnt,
                        score: cand_score(n, cnt, max_ov, sum_ov, k_tgt, donor.src_f, cur_f),
                        squares: sq,
                    });
                }
            }
        }
    }

    out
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
            let r = square_r(a.angle);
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

fn complete_to_n(mut sq: Vec<Square>, n: usize, target_l: f64) -> Vec<Square> {
    if sq.len() > n {
        sq = prune_to_n(sq, n, target_l);
    } else if sq.len() < n {
        let need = n - sq.len();
        let p_tmp = Packing {
            n: sq.len(),
            squares: sq.clone(),
        };
        let voids = find_top_voids(&p_tmp, target_l, 0.20, 4);
        for k in 0..need {
            if let Some(&(vx, vy, _)) = voids.get(k) {
                sq.push(Square {
                    x: vx,
                    y: vy,
                    angle: 0.0,
                });
            } else {
                sq.push(Square {
                    x: 0.5 * target_l,
                    y: 0.5 * target_l,
                    angle: 0.0,
                });
            }
        }
    }
    sq
}

fn select_diversified(
    mut down: Vec<RawCand>,
    mut up: Vec<RawCand>,
    max_relax: usize,
) -> Vec<RawCand> {
    let cmp = |a: &RawCand, b: &RawCand| {
        a.score
            .partial_cmp(&b.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    };
    down.sort_by(cmp);
    up.sort_by(cmp);

    let mut donor_cnt: HashMap<(usize, &'static str), usize> = HashMap::new();
    let mut quad_cnt: HashMap<(usize, &'static str, u8, u8), usize> = HashMap::new();
    let mut picked: Vec<RawCand> = Vec::with_capacity(max_relax);

    let mut try_pick = |c: RawCand, picked: &mut Vec<RawCand>| -> bool {
        let dk = (c.src_n, c.op);
        let qx = (c.xc / (c.src_l * 0.5).max(1e-6)).floor().clamp(0.0, 1.0) as u8;
        let qy = (c.yc / (c.src_l * 0.5).max(1e-6)).floor().clamp(0.0, 1.0) as u8;
        let qk = (c.src_n, c.op, qx, qy);
        let dc = donor_cnt.get(&dk).copied().unwrap_or(0);
        let qc = quad_cnt.get(&qk).copied().unwrap_or(0);
        if dc >= 6 || qc >= 2 {
            return false;
        }
        donor_cnt.insert(dk, dc + 1);
        quad_cnt.insert(qk, qc + 1);
        picked.push(c);
        true
    };

    let half = max_relax / 2;
    let mut down_left: Vec<RawCand> = Vec::new();
    let mut up_left: Vec<RawCand> = Vec::new();

    for c in down {
        if picked.len() < half {
            if !try_pick(c.clone(), &mut picked) {
                down_left.push(c);
            }
        } else {
            down_left.push(c);
        }
    }
    for c in up {
        if picked.len() < max_relax {
            if !try_pick(c.clone(), &mut picked) {
                up_left.push(c);
            }
        } else {
            up_left.push(c);
        }
    }
    // Backfill remaining slots from leftover down/up sorted by score
    if picked.len() < max_relax {
        let mut rest: Vec<RawCand> = Vec::with_capacity(down_left.len() + up_left.len());
        rest.extend(down_left);
        rest.extend(up_left);
        rest.sort_by(cmp);
        let mut skipped: Vec<RawCand> = Vec::new();
        for c in rest {
            if picked.len() >= max_relax {
                break;
            }
            if !try_pick(c.clone(), &mut picked) {
                skipped.push(c);
            }
        }
        // Final fill ignoring per-donor cap if still short of max_relax
        if picked.len() < max_relax {
            for c in skipped {
                if picked.len() >= max_relax {
                    break;
                }
                picked.push(c);
            }
        }
    }
    picked.truncate(max_relax);
    picked
}

pub fn run_family_scale(
    store_dir: &Path,
    ns: &[usize],
    max_relax: usize,
    threads: usize,
    clearance: f64,
    out_jsonl: &Path,
) -> Result<(), String> {
    let store = load_all_store(store_dir);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon build: {}", e))?;

    let params_soft = EnergyParams {
        clearance: 1e-11,
        eps_abs: 1e-5,
        tau_smin: 8e-3,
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

    for &n in ns {
        let t0 = Instant::now();
        let (_, cur_l) = match store.get(n).and_then(|o| o.as_ref()) {
            Some(v) => v,
            None => {
                println!("[family-scale] n={:4} missing in store, skip", n);
                continue;
            }
        };
        let cur_l = *cur_l;
        let k_tgt = cur_l.floor() as usize;
        let cur_f = cur_l - k_tgt as f64;
        let d_tgt = n as i32 - (k_tgt as i32 * k_tgt as i32);
        let lb_l = (n as f64).sqrt();

        let (down_donors, up_donors) = discover_donors(&store, n, cur_l);
        let n_donors = down_donors.len() + up_donors.len();
        if n_donors == 0 {
            println!(
                "[family-scale] n={:4} (k={:2},d={:2}) cur={:.6} donors=0 | {:.1}s",
                n,
                k_tgt,
                d_tgt,
                cur_l,
                t0.elapsed().as_secs_f64()
            );
            continue;
        }

        let (down_cands, up_cands): (Vec<RawCand>, Vec<RawCand>) = pool.install(|| {
            let dc: Vec<RawCand> = down_donors
                .par_iter()
                .flat_map(|d| generate_shrink_cands(d, n, k_tgt, cur_f))
                .collect();
            let uc: Vec<RawCand> = up_donors
                .par_iter()
                .flat_map(|d| generate_grow_cands(d, n, k_tgt, cur_f))
                .collect();
            (dc, uc)
        });
        let n_cands = down_cands.len() + up_cands.len();

        let selected = select_diversified(down_cands, up_cands, max_relax);
        let relax_queue: Vec<RelaxCand> = selected
            .into_iter()
            .filter_map(|c| {
                if c.squares.is_empty() {
                    return None;
                }
                let sq = complete_to_n(c.squares, n, cur_l);
                if sq.len() != n {
                    return None;
                }
                Some(RelaxCand {
                    op: c.op,
                    src_n: c.src_n,
                    step: c.step,
                    raw_cnt: c.raw_cnt,
                    squares: sq,
                })
            })
            .collect();
        let n_rel = relax_queue.len();

        let slp_cnt = AtomicUsize::new(0);
        let mut relaxed: Vec<(String, f64, Packing)> = pool.install(|| {
            relax_queue
                .into_par_iter()
                .map_init(
                    || (Lbfgs::new(10), HighsCtx::new()),
                    |(lbfgs, ctx), mc| {
                        let mut p = Packing {
                            n,
                            squares: mc.squares,
                        };
                        center_packing(&mut p);
                        p.canonicalize();
                        let mut x = p.to_vec();

                        // Stage 1: gentle soft melt
                        let l_s1 = (cur_l + 0.03).max(measure_side(&p) + 0.01);
                        lbfgs.minimize_fixed_l(&mut x, n, l_s1, &params_soft, 180, 1e-10);
                        // Stage 2a & 2b: joint (x, y, theta, L) compaction
                        let mut l_cur = measure_side(&Packing::from_vec(n, &x)).max(cur_l + 0.015);
                        lbfgs.minimize_joint_l(&mut x, n, &mut l_cur, &params_mid, 0.030, 200);
                        lbfgs.minimize_joint_l(&mut x, n, &mut l_cur, &params_mid, 0.010, 200);
                        // Stage 3: sharp feasibility polish
                        let l_s3 = measure_side(&Packing::from_vec(n, &x)).max(lb_l) + 0.002;
                        lbfgs.minimize_fixed_l(&mut x, n, l_s3, &params_sharp, 220, 1e-12);

                        let mut p_rel = Packing::from_vec(n, &x);
                        let mut ov = max_overlap(&p_rel.squares, 0.0);
                        let l_m = measure_side(&p_rel);
                        if ov >= 0.040 || l_m >= cur_l + 0.06 {
                            return None;
                        }

                        for _ in 0..4 {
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

                        let res = slp_compact_with_ctx(ctx, &p_rel, clearance, 180, 0.020, 1e-11)?;
                        if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
                            slp_cnt.fetch_add(1, Ordering::Relaxed);
                            let tag = format!(
                                "fscale_{}_from{}_s{}_raw{}",
                                mc.op, mc.src_n, mc.step, mc.raw_cnt
                            );
                            return Some((tag, res.l_side, res.packing));
                        }
                        None
                    },
                )
                .filter_map(|x| x)
                .collect()
        });

        relaxed.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let winners: Vec<&(String, f64, Packing)> = relaxed
            .iter()
            .filter(|(_, l, _)| *l < cur_l - 1e-11)
            .take(3)
            .collect();
        for (tag, _, pk) in &winners {
            let rec = pk.to_candidate_record(tag);
            append_candidate_jsonl(out_jsonl, &rec)?;
        }

        let n_slp = slp_cnt.load(Ordering::Relaxed);
        if let Some((btag, bl, _)) = relaxed.first() {
            println!(
                "[family-scale] n={:4} (k={:2},d={:2}) cur={:.6} donors={} cands={} rel={} slp_ok={} best_L={:.6} (delta={:+.6}) [{}] wins={} | {:.1}s",
                n,
                k_tgt,
                d_tgt,
                cur_l,
                n_donors,
                n_cands,
                n_rel,
                n_slp,
                bl,
                bl - cur_l,
                btag,
                winners.len(),
                t0.elapsed().as_secs_f64()
            );
        } else {
            println!(
                "[family-scale] n={:4} (k={:2},d={:2}) cur={:.6} donors={} cands={} rel={} slp_ok={} best_L=n/a wins=0 | {:.1}s",
                n,
                k_tgt,
                d_tgt,
                cur_l,
                n_donors,
                n_cands,
                n_rel,
                n_slp,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_family_scale_smoke() {
        let store_dir = Path::new("../solutions/best");
        if !store_dir.exists() {
            return;
        }
        let store = load_all_store(store_dir);
        let (_, cur_l) = store[793].as_ref().expect("n=793 must exist in store");
        let k_tgt = cur_l.floor() as usize;
        let cur_f = cur_l - k_tgt as f64;

        let (down_donors, up_donors) = discover_donors(&store, 793, *cur_l);
        assert!(
            !down_donors.is_empty() && !up_donors.is_empty(),
            "expected both down and up donors for n=793, got down={} up={}",
            down_donors.len(),
            up_donors.len()
        );

        assert!(
            down_donors.iter().any(|d| d.src_n == 850),
            "expected same-family donor n=850 for n=793"
        );
        let down_cands: usize = down_donors
            .iter()
            .take(3)
            .map(|d| generate_shrink_cands(d, 793, k_tgt, cur_f).len())
            .sum();
        let up_cands: usize = up_donors
            .iter()
            .take(3)
            .map(|d| generate_grow_cands(d, 793, k_tgt, cur_f).len())
            .sum();
        assert!(down_cands > 0, "expected shrink candidates from top down donors");
        assert!(up_cands > 0, "expected grow candidates from top up donors");

        let out_jsonl = Path::new("/tmp/test_family_scale.jsonl");
        let _ = std::fs::remove_file(out_jsonl);
        let res = run_family_scale(store_dir, &[793], 8, 4, 1.5e-13, out_jsonl);
        assert!(res.is_ok(), "family_scale smoke failed: {:?}", res.err());
        let _ = std::fs::remove_file(out_jsonl);
    }
}
