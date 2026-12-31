use crate::closure::load_all_store;
use crate::dd_sat::center_packing;
use crate::geom::max_overlap;
use crate::model::{append_candidate_jsonl, Packing, Square};
use crate::slp::{slp_rect_compact_with_ctx, HighsCtx};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

#[derive(Clone)]
pub struct RectGadget {
    pub w: f64,
    pub h: f64,
    pub m: usize,
    pub excess: i32,
    pub donor_n: usize,
    pub tag: String,
    pub squares: Vec<Square>,
}

impl RectGadget {
    pub fn transpose(&self) -> Self {
        let squares = self
            .squares
            .iter()
            .map(|s| Square {
                x: s.y,
                y: s.x,
                angle: -s.angle,
            })
            .collect();
        Self {
            w: self.h,
            h: self.w,
            m: self.m,
            excess: self.excess,
            donor_n: self.donor_n,
            tag: format!("{}_T", self.tag),
            squares,
        }
    }
}

#[inline]
fn sq_half_ext(angle: f64) -> f64 {
    let (sa, ca) = angle.sin_cos();
    0.5 * (ca.abs() + sa.abs())
}

#[inline]
fn wrap_pi4(a: f64) -> f64 {
    let half_pi = std::f64::consts::FRAC_PI_2;
    let qrtr_pi = std::f64::consts::FRAC_PI_4;
    a - half_pi * ((a + qrtr_pi) / half_pi).floor()
}

pub(crate) fn normalize_gadget(
    sqs: &[Square],
    donor_n: usize,
    tag: String,
    verify_ov: bool,
) -> Option<RectGadget> {
    if sqs.is_empty() {
        return None;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in sqs {
        let r = sq_half_ext(s.angle);
        min_x = min_x.min(s.x - r);
        max_x = max_x.max(s.x + r);
        min_y = min_y.min(s.y - r);
        max_y = max_y.max(s.y + r);
    }
    let w = max_x - min_x;
    let h = max_y - min_y;
    if !w.is_finite() || !h.is_finite() || w < 0.99 || h < 0.99 {
        return None;
    }
    let norm: Vec<Square> = sqs
        .iter()
        .map(|s| Square {
            x: s.x - min_x,
            y: s.y - min_y,
            angle: wrap_pi4(s.angle),
        })
        .collect();
    if verify_ov && max_overlap(&norm, 0.0) > 0.0 {
        return None;
    }
    let m = norm.len();
    let base_cap = ((w + 1e-7).floor().max(0.0) as i32) * ((h + 1e-7).floor().max(0.0) as i32);
    let excess = m as i32 - base_cap;
    Some(RectGadget {
        w,
        h,
        m,
        excess,
        donor_n,
        tag,
        squares: norm,
    })
}

fn harvest_from_packing(p: &Packing, source_tag: &str, out: &mut Vec<RectGadget>) {
    let n = p.n;
    if n < 5 {
        return;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut sqs = Vec::with_capacity(n);
    let mut xa0 = Vec::with_capacity(n);
    let mut xa1 = Vec::with_capacity(n);
    let mut ya0 = Vec::with_capacity(n);
    let mut ya1 = Vec::with_capacity(n);

    for s in &p.squares {
        let a = wrap_pi4(s.angle);
        let r = sq_half_ext(a);
        min_x = min_x.min(s.x - r);
        max_x = max_x.max(s.x + r);
        min_y = min_y.min(s.y - r);
        max_y = max_y.max(s.y + r);
        sqs.push(Square { x: s.x, y: s.y, angle: a });
    }
    let l = (max_x - min_x).max(max_y - min_y);
    for s in &mut sqs {
        let r = sq_half_ext(s.angle);
        s.x -= min_x;
        s.y -= min_y;
        xa0.push(s.x - r);
        xa1.push(s.x + r);
        ya0.push(s.y - r);
        ya1.push(s.y + r);
    }

    // 1. Full packing
    if let Some(g) = normalize_gadget(&sqs, n, format!("full_{}{}", n, source_tag), false) {
        out.push(g);
    }

    // 2. Exact 1-axis fault-line sub-rectangles (both axes)
    for axis in 0..2 {
        let (lo, hi) = if axis == 0 { (&xa0, &xa1) } else { (&ya0, &ya1) };
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| lo[a].partial_cmp(&lo[b]).unwrap());
        let mut cuts = vec![0.0f64];
        let mut cur_max = -1.0f64;
        for &idx in &order {
            if cur_max >= 0.0 && lo[idx] >= cur_max - 1e-6 {
                cuts.push(0.5 * (cur_max + lo[idx]));
            }
            if hi[idx] > cur_max {
                cur_max = hi[idx];
            }
        }
        cuts.push(l);
        if cuts.len() > 2 {
            for i in 0..cuts.len() - 1 {
                for j in i + 1..cuts.len() {
                    if (i == 0 && j == cuts.len() - 1) || cuts[j] - cuts[i] < 1.5 {
                        continue;
                    }
                    let sub: Vec<Square> = (0..n)
                        .filter(|&k| lo[k] >= cuts[i] - 1e-5 && hi[k] <= cuts[j] + 1e-5)
                        .map(|k| sqs[k])
                        .collect();
                    if sub.len() >= 5 {
                        if let Some(g) = normalize_gadget(
                            &sub,
                            n,
                            format!("flt{}_{}{}", axis, n, source_tag),
                            false,
                        ) {
                            if g.excess >= 1 {
                                out.push(g);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. Tilted component AABBs (+, -, all) including interior uprights + long-axis end slices
    let mut tilted_strips: Vec<RectGadget> = Vec::new();
    for mode in 0..3 {
        let mut ax0 = f64::INFINITY;
        let mut ax1 = f64::NEG_INFINITY;
        let mut ay0 = f64::INFINITY;
        let mut ay1 = f64::NEG_INFINITY;
        let mut cnt = 0usize;
        for k in 0..n {
            let a = sqs[k].angle;
            let hit = match mode {
                0 => a > 0.035,
                1 => a < -0.035,
                _ => a.abs() > 0.035,
            };
            if hit {
                ax0 = ax0.min(xa0[k]);
                ax1 = ax1.max(xa1[k]);
                ay0 = ay0.min(ya0[k]);
                ay1 = ay1.max(ya1[k]);
                cnt += 1;
            }
        }
        if cnt < 4 {
            continue;
        }
        let sub: Vec<Square> = (0..n)
            .filter(|&k| {
                xa0[k] >= ax0 - 1e-4
                    && xa1[k] <= ax1 + 1e-4
                    && ya0[k] >= ay0 - 1e-4
                    && ya1[k] <= ay1 + 1e-4
            })
            .map(|k| sqs[k])
            .collect();
        let lbl = match mode {
            0 => "pos",
            1 => "neg",
            _ => "tlt",
        };
        if let Some(g) = normalize_gadget(&sub, n, format!("{}_{}{}", lbl, n, source_tag), false) {
            if g.excess >= 1 {
                if g.w.max(g.h) >= 8.0 {
                    tilted_strips.push(g.clone());
                }
                out.push(g);
            }
        }
    }

    // 4. Wall-strip order-statistic crops (all 4 walls, fractional-width + corner-trimmed!)
    if l >= 5.0 {
        let frac_l = l - l.floor();
        let f_offsets: [f64; 3] = [(frac_l + 0.02).clamp(0.35, 0.96), 0.78, 0.99];
        let mut cut = 3.0;
        while cut <= l - 1.0 {
            for (fi, &foff) in f_offsets.iter().enumerate() {
                let masks: [(&str, f64); 4] = [
                    ("wl", cut + foff),
                    ("wr", l - cut - foff),
                    ("wb", cut + foff),
                    ("wt", l - cut - foff),
                ];
                for (mi, &(lbl, thr)) in masks.iter().enumerate() {
                    let sub_idx: Vec<usize> = (0..n)
                        .filter(|&k| match mi {
                            0 => xa1[k] <= thr,
                            1 => xa0[k] >= thr,
                            2 => ya1[k] <= thr,
                            _ => ya0[k] >= thr,
                        })
                        .collect();
                    if sub_idx.len() < 6 || sub_idx.len() >= n {
                        continue;
                    }
                    let sub: Vec<Square> = sub_idx.iter().map(|&k| sqs[k]).collect();
                    if let Some(g) = normalize_gadget(
                        &sub,
                        n,
                        format!("{}{}_{}{}", lbl, cut as i32, n, source_tag),
                        false,
                    ) {
                        let not_both_94 = (g.w - g.w.floor()) <= 0.94 || (g.h - g.h.floor()) <= 0.94;
                        if g.excess >= 1 && (not_both_94 || fi == 2) {
                            if fi == 0 && g.w.max(g.h) >= 8.0 && g.w.min(g.h) <= 13.5 {
                                tilted_strips.push(g.clone());
                            }
                            out.push(g);
                        }
                    }

                    // Corner-trimmed strips: isolate 2-band arm without perpendicular corner band
                    if fi == 0 && cut >= 4.0 && cut <= 14.0 {
                        let is_vert = mi <= 1;
                        for &trim in &[3.0f64, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0] {
                            if l - trim < 6.0 {
                                continue;
                            }
                            for side in 0..2 {
                                let tsub: Vec<Square> = sub_idx
                                    .iter()
                                    .copied()
                                    .filter(|&k| {
                                        if is_vert {
                                            if side == 0 { ya0[k] >= trim - 0.02 } else { ya1[k] <= l - trim + 0.02 }
                                        } else {
                                            if side == 0 { xa0[k] >= trim - 0.02 } else { xa1[k] <= l - trim + 0.02 }
                                        }
                                    })
                                    .map(|k| sqs[k])
                                    .collect();
                                if tsub.len() >= 12 {
                                    if let Some(tg) = normalize_gadget(
                                        &tsub,
                                        n,
                                        format!("{}{}_c{}{}_{}{}", lbl, cut as i32, side, trim as i32, n, source_tag),
                                        false,
                                    ) {
                                        if tg.excess >= 1 && ((tg.w - tg.w.floor()) <= 0.94 || (tg.h - tg.h.floor()) <= 0.94) {
                                            out.push(tg);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cut += 1.0;
        }
    }

    // 4b. Long-axis end slices (t = 1..=8 off both ends of dense tilted strips!)
    for sg in &tilted_strips {
        let along_y = sg.h >= sg.w;
        let len = if along_y { sg.h } else { sg.w };
        for t in 1..=8usize {
            let tf = t as f64;
            if len - tf < 4.0 {
                break;
            }
            // Trim top/right
            let sub_hi: Vec<Square> = sg
                .squares
                .iter()
                .filter(|s| {
                    let r = sq_half_ext(s.angle);
                    let c = if along_y { s.y } else { s.x };
                    c + r <= len - tf + 0.02
                })
                .copied()
                .collect();
            if sub_hi.len() >= 8 {
                if let Some(g) =
                    normalize_gadget(&sub_hi, n, format!("{}_sH{}", sg.tag, t), false)
                {
                    if g.excess >= 1 {
                        out.push(g);
                    }
                }
            }
            // Trim bottom/left
            let sub_lo: Vec<Square> = sg
                .squares
                .iter()
                .filter(|s| {
                    let r = sq_half_ext(s.angle);
                    let c = if along_y { s.y } else { s.x };
                    c - r >= tf - 0.02
                })
                .copied()
                .collect();
            if sub_lo.len() >= 8 {
                if let Some(g) =
                    normalize_gadget(&sub_lo, n, format!("{}_sL{}", sg.tag, t), false)
                {
                    if g.excess >= 1 {
                        out.push(g);
                    }
                }
            }
        }
    }

    // 5. 2D corner crops near floor(L/2) ± 4 from all 4 corners
    if l >= 9.0 {
        let mid = (0.5 * l).floor();
        let lo_c = (mid - 4.0).max(3.5);
        let hi_c = (mid + 4.0).min(l - 2.0);
        let mut cx = lo_c;
        while cx <= hi_c {
            let mut cy = lo_c;
            while cy <= hi_c {
                for corner in 0..4 {
                    let sub: Vec<Square> = (0..n)
                        .filter(|&k| match corner {
                            0 => xa1[k] <= cx + 0.01 && ya1[k] <= cy + 0.01,
                            1 => xa0[k] >= l - cx - 0.01 && ya1[k] <= cy + 0.01,
                            2 => xa1[k] <= cx + 0.01 && ya0[k] >= l - cy - 0.01,
                            _ => xa0[k] >= l - cx - 0.01 && ya0[k] >= l - cy - 0.01,
                        })
                        .map(|k| sqs[k])
                        .collect();
                    if sub.len() >= 8 && sub.len() < n {
                        if let Some(g) = normalize_gadget(
                            &sub,
                            n,
                            format!("crn{}_{}{}", corner, n, source_tag),
                            false,
                        ) {
                            if g.excess >= 1 {
                                out.push(g);
                            }
                        }
                    }
                }
                cy += 2.0;
            }
            cx += 2.0;
        }
    }
}

/// Exact 2D Pareto pruning per square count `m` (plus keeping 90-degree transposes).
pub(crate) fn pareto_prune_gadgets(raw: Vec<RectGadget>) -> Vec<RectGadget> {
    let mut by_m: BTreeMap<usize, Vec<RectGadget>> = BTreeMap::new();
    for g in raw {
        if g.m < 5 || g.w < 0.99 || g.h < 0.99 {
            continue;
        }
        let is_sq = (g.w - g.h).abs() < 1e-6;
        let m = g.m;
        if !is_sq {
            let gt = g.transpose();
            by_m.entry(m).or_default().push(gt);
        }
        by_m.entry(m).or_default().push(g);
    }

    let mut out = Vec::new();
    for (_, mut list) in by_m {
        list.sort_by(|a, b| {
            a.w.partial_cmp(&b.w)
                .unwrap()
                .then_with(|| a.h.partial_cmp(&b.h).unwrap())
        });
        let mut min_h = f64::INFINITY;
        for g in list {
            if g.h < min_h - 1e-7 {
                min_h = g.h;
                out.push(g);
            }
        }
    }
    out
}

/// Parse extra public CSV submissions for alternative zero-overlap donor packings.
fn load_extra_csv_packings(
    dir: &Path,
    store_l: &[f64],
) -> Vec<(Packing, String)> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<_> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("csv"))
        .collect();
    files.sort();

    let mut seen_key: HashSet<(usize, i64)> = HashSet::new();
    let mut per_n_cnt: HashMap<usize, usize> = HashMap::new();
    let mut out: Vec<(Packing, String)> = Vec::new();

    for path in files {
        let Ok(f) = File::open(&path) else { continue };
        let short_tag = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("csv")
            .chars()
            .take(6)
            .collect::<String>();
        let mut by_n: BTreeMap<usize, Vec<Square>> = BTreeMap::new();
        for (li, line) in BufReader::new(f).lines().enumerate() {
            if li == 0 {
                continue;
            }
            let Ok(line) = line else { continue };
            let mut it = line.split(',');
            let _id = it.next();
            let Some(ns) = it.next() else { continue };
            let _sid = it.next();
            let (Some(xs), Some(ys), Some(as_)) = (it.next(), it.next(), it.next()) else {
                continue;
            };
            let (Ok(n), Ok(x), Ok(y), Ok(a)) = (
                ns.parse::<usize>(),
                xs.parse::<f64>(),
                ys.parse::<f64>(),
                as_.parse::<f64>(),
            ) else {
                continue;
            };
            if (10..=1000).contains(&n) && x.is_finite() && y.is_finite() && a.is_finite() {
                by_n.entry(n).or_default().push(Square { x, y, angle: a });
            }
        }
        for (n, sqs) in by_n {
            if sqs.len() != n || per_n_cnt.get(&n).copied().unwrap_or(0) >= 2 {
                continue;
            }
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for s in &sqs {
                let r = sq_half_ext(s.angle);
                min_x = min_x.min(s.x - r);
                max_x = max_x.max(s.x + r);
                min_y = min_y.min(s.y - r);
                max_y = max_y.max(s.y + r);
            }
            let l = (max_x - min_x).max(max_y - min_y);
            if (l - store_l[n]).abs() <= 1e-6 || l > store_l[n] + 0.08 {
                continue;
            }
            let key = (n, (l * 1e5).round() as i64);
            if seen_key.contains(&key) {
                continue;
            }
            if max_overlap(&sqs, 0.0) > 0.0 {
                continue;
            }
            seen_key.insert(key);
            *per_n_cnt.entry(n).or_insert(0) += 1;
            out.push((Packing { n, squares: sqs }, format!("_{}", short_tag)));
        }
    }
    out
}

/// Phase B: Parallel Rectangular Contact-LP Stretcher ("Stretch").
fn stretch_gadgets(
    pareto: &[RectGadget],
    stretch_top: usize,
) -> (Vec<RectGadget>, usize, usize) {
    // Rank dense non-square & compact gadgets with m in 15..=320
    let mut cands: Vec<(f64, usize)> = Vec::new();
    let mut seen: HashSet<(usize, i32, i32)> = HashSet::new();
    for (idx, g) in pareto.iter().enumerate() {
        if g.m < 15 || g.m > 320 || g.excess < 1 {
            continue;
        }
        let key = (g.m, (g.w * 10.0) as i32, (g.h * 10.0) as i32);
        if !seen.insert(key) {
            continue;
        }
        let score = (g.excess as f64) * 2.0 / (g.w + g.h) + 0.1 * (g.excess as f64);
        cands.push((score, idx));
    }
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    cands.truncate(stretch_top);

    let dhs = [-0.70f64, -0.35, -0.15, 0.15, 0.35, 0.70, 1.20];
    let dws = [-0.30f64, -0.12, 0.12, 0.30];

    let results: Vec<(usize, usize, Vec<RectGadget>)> = cands
        .par_iter()
        .map(|&(_, idx)| {
            let g = &pareto[idx];
            let base_g = if g.h >= g.w { g.clone() } else { g.transpose() };
            let mut ctx = HighsCtx::new();
            ctx.set_time_limit(2.0);
            let mut tried = 0usize;
            let mut ok = 0usize;
            let mut made = Vec::new();

            // Stretch / compress long axis (h_fixed)
            let p_long = Packing {
                n: base_g.m,
                squares: base_g.squares.clone(),
            };
            for &dh in &dhs {
                let h_tgt = base_g.h + dh;
                if h_tgt < 2.0 {
                    continue;
                }
                tried += 1;
                if let Some((sp, fw, fh)) =
                    slp_rect_compact_with_ctx(&mut ctx, &p_long, h_tgt, 1e-11, 14, 0.02, 1e-7)
                {
                    let ex = sp.n as i32
                        - ((fw + 1e-7).floor() as i32) * ((fh + 1e-7).floor() as i32);
                    if ex >= 1
                        || (fw < base_g.w - 1e-3 && sp.n as f64 > (fw - 0.99).max(0.0) * (fh - 0.99).max(0.0))
                    {
                        if let Some(ng) = normalize_gadget(
                            &sp.squares,
                            base_g.donor_n,
                            format!("{}_strH{:+.2}", base_g.tag, dh),
                            true,
                        ) {
                            if ng.excess >= 1 || ng.w < base_g.w - 1e-3 {
                                ok += 1;
                                made.push(ng);
                            }
                        }
                    }
                }
            }

            // Compress / stretch short axis (transpose so w is fixed as h_fixed)
            let bt = base_g.transpose();
            let p_short = Packing {
                n: bt.m,
                squares: bt.squares.clone(),
            };
            for &dw in &dws {
                let h_tgt = bt.h + dw;
                if h_tgt < 2.0 {
                    continue;
                }
                tried += 1;
                if let Some((sp, fw, fh)) =
                    slp_rect_compact_with_ctx(&mut ctx, &p_short, h_tgt, 1e-11, 14, 0.02, 1e-7)
                {
                    let ex = sp.n as i32
                        - ((fw + 1e-7).floor() as i32) * ((fh + 1e-7).floor() as i32);
                    if ex >= 1
                        || (fw < bt.w - 1e-3 && sp.n as f64 > (fw - 0.99).max(0.0) * (fh - 0.99).max(0.0))
                    {
                        if let Some(ng) = normalize_gadget(
                            &sp.squares,
                            bt.donor_n,
                            format!("{}_strW{:+.2}", bt.tag, dw),
                            true,
                        ) {
                            if ng.excess >= 1 || ng.w < bt.w - 1e-3 {
                                ok += 1;
                                made.push(ng);
                            }
                        }
                    }
                }
            }
            (tried, ok, made)
        })
        .collect();

    let mut total_tried = 0usize;
    let mut total_ok = 0usize;
    let mut made_all = Vec::new();
    for (tr, ok, m) in results {
        total_tried += tr;
        total_ok += ok;
        made_all.extend(m);
    }
    (made_all, total_tried, total_ok)
}

/// Fast index returning the maximum-square-count packing (upright grid OR Pareto gadget)
/// fitting strictly inside `w_box × h_box`.
struct GadgetIndex<'a> {
    gadgets: &'a [RectGadget],
    by_m_desc: Vec<usize>,
}

impl<'a> GadgetIndex<'a> {
    fn new(gadgets: &'a [RectGadget]) -> Self {
        let mut by_m_desc: Vec<usize> = (0..gadgets.len()).collect();
        by_m_desc.sort_by(|&a, &b| gadgets[b].m.cmp(&gadgets[a].m));
        Self { gadgets, by_m_desc }
    }

    /// Returns `(best_m, opt_gadget_idx, realized_w, realized_h)`.
    #[inline]
    fn best_fit(&self, w_box: f64, h_box: f64) -> (usize, Option<usize>, f64, f64) {
        if w_box < 1.0 - 1e-12 || h_box < 1.0 - 1e-12 {
            return (0, None, 0.0, 0.0);
        }
        let aw = (w_box + 1e-11).floor().max(0.0) as usize;
        let ah = (h_box + 1e-11).floor().max(0.0) as usize;
        let mut best_m = aw * ah;
        let mut best_g: Option<usize> = None;
        let mut best_w = aw as f64;
        let mut best_h = ah as f64;

        for &gi in &self.by_m_desc {
            let g = &self.gadgets[gi];
            if g.m <= best_m {
                break;
            }
            if g.w <= w_box + 1e-12 && g.h <= h_box + 1e-12 {
                best_m = g.m;
                best_g = Some(gi);
                best_w = g.w;
                best_h = g.h;
                break;
            }
        }
        (best_m, best_g, best_w, best_h)
    }
}

#[derive(Clone)]
struct BlockPlace {
    ox: f64,
    oy: f64,
    w_box: f64,
    h_box: f64,
    gadget_idx: Option<usize>,
}

fn assemble_and_trim(
    blocks: &[BlockPlace],
    gadgets: &[RectGadget],
    target_n: usize,
) -> Option<(Packing, f64)> {
    let mut sqs: Vec<(Square, bool, f64)> = Vec::new(); // (sq, is_upright_fill, border_score)
    for b in blocks {
        if let Some(gi) = b.gadget_idx {
            let g = &gadgets[gi];
            for s in &g.squares {
                sqs.push((
                    Square {
                        x: b.ox + s.x,
                        y: b.oy + s.y,
                        angle: s.angle,
                    },
                    false,
                    (s.x - 0.5 * g.w).abs() + (s.y - 0.5 * g.h).abs(),
                ));
            }
        } else {
            let aw = (b.w_box + 1e-11).floor().max(0.0) as usize;
            let ah = (b.h_box + 1e-11).floor().max(0.0) as usize;
            for ix in 0..aw {
                for iy in 0..ah {
                    let x = b.ox + ix as f64 + 0.5;
                    let y = b.oy + iy as f64 + 0.5;
                    let edge_d = (ix == 0 || ix + 1 == aw || iy == 0 || iy + 1 == ah) as i32;
                    sqs.push((
                        Square { x, y, angle: 0.0 },
                        true,
                        edge_d as f64 * 100.0 + ix as f64 + iy as f64,
                    ));
                }
            }
        }
    }
    if sqs.len() < target_n {
        return None;
    }

    // Compute exact bounding box center to trim surplus farthest from center (preferring upright fill)
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for (s, _, _) in &sqs {
        let r = sq_half_ext(s.angle);
        min_x = min_x.min(s.x - r);
        max_x = max_x.max(s.x + r);
        min_y = min_y.min(s.y - r);
        max_y = max_y.max(s.y + r);
    }
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);

    if sqs.len() > target_n {
        let drop_cnt = sqs.len() - target_n;
        let mut order: Vec<usize> = (0..sqs.len()).collect();
        order.sort_by(|&a, &b| {
            let da = (sqs[a].0.x - cx).powi(2) + (sqs[a].0.y - cy).powi(2);
            let db = (sqs[b].0.x - cx).powi(2) + (sqs[b].0.y - cy).powi(2);
            sqs[b]
                .1
                .cmp(&sqs[a].1)
                .then_with(|| db.partial_cmp(&da).unwrap())
        });
        let mut drop_flag = vec![false; sqs.len()];
        for &idx in &order[..drop_cnt] {
            drop_flag[idx] = true;
        }
        let mut kept = Vec::with_capacity(target_n);
        for (i, (s, _, _)) in sqs.into_iter().enumerate() {
            if !drop_flag[i] {
                kept.push(s);
            }
        }
        let mut p = Packing {
            n: target_n,
            squares: kept,
        };
        if max_overlap(&p.squares, 0.0) > 1e-11 {
            return None;
        }
        center_packing(&mut p);
        let l_real = crate::geom::measure_side(&p);
        return Some((p, l_real));
    }

    let kept: Vec<Square> = sqs.into_iter().map(|(s, _, _)| s).collect();
    let mut p = Packing {
        n: target_n,
        squares: kept,
    };
    if max_overlap(&p.squares, 0.0) > 1e-11 {
        return None;
    }
    center_packing(&mut p);
    let l_real = crate::geom::measure_side(&p);
    Some((p, l_real))
}

#[derive(Clone)]
struct CompCand {
    l_real: f64,
    tag: String,
    blocks: Vec<BlockPlace>,
}

fn compose_for_n(
    n: usize,
    cur_l: f64,
    near_margin: f64,
    top_k: usize,
    gadgets: &[RectGadget],
    gidx: &GadgetIndex<'_>,
) -> Vec<(Packing, f64, String)> {
    let l_cap = cur_l + near_margin;
    let l_ref_tight = (cur_l - 0.002).max((n as f64).sqrt());
    let k_ref = (l_cap + 1e-9).floor() as usize;
    let mut cands: Vec<CompCand> = Vec::new();

    // Template 1: 1-Gadget + Upright L-Border
    for (gi, g) in gadgets.iter().enumerate() {
        if g.w > l_cap + 1e-9 || g.h > l_cap + 1e-9 || g.m >= n || g.excess < 1 {
            continue;
        }
        let fw = (g.w + 1e-9).floor() as usize;
        let rem_max_r = (l_cap - g.w + 1e-9).floor().max(0.0) as usize;
        let rem_max_t = (l_cap - g.h + 1e-9).floor().max(0.0) as usize;
        // Quick upper bound check
        if g.m + rem_max_r * k_ref + fw * rem_max_t < n {
            continue;
        }
        // Try both orientations of splitting the L-corner:
        // A: right strip [g.w, L] x [0, L], top strip [0, g.w] x [g.h, L]
        let mut best_l = f64::INFINITY;
        let mut best_blocks: Option<Vec<BlockPlace>> = None;
        for kr in 0..=rem_max_r {
            let need = n.saturating_sub(g.m + kr * k_ref);
            let kt = if fw > 0 { (need + fw - 1) / fw } else if need == 0 { 0 } else { continue };
            if kt > rem_max_t + 1 {
                continue;
            }
            let l_real = (g.w + kr as f64).max(g.h + kt as f64);
            let k_eff = (l_real + 1e-9).floor() as usize;
            let tot = g.m + kr * k_eff + fw * kt;
            if tot >= n && l_real <= l_cap + 1e-9 && l_real < best_l {
                best_l = l_real;
                let mut blks = vec![BlockPlace {
                    ox: 0.0,
                    oy: 0.0,
                    w_box: g.w,
                    h_box: g.h,
                    gadget_idx: Some(gi),
                }];
                if kr > 0 {
                    blks.push(BlockPlace {
                        ox: g.w,
                        oy: 0.0,
                        w_box: kr as f64,
                        h_box: k_eff as f64,
                        gadget_idx: None,
                    });
                }
                if kt > 0 {
                    blks.push(BlockPlace {
                        ox: 0.0,
                        oy: g.h,
                        w_box: fw as f64,
                        h_box: kt as f64,
                        gadget_idx: None,
                    });
                }
                best_blocks = Some(blks);
            }
        }
        if let Some(blks) = best_blocks {
            cands.push(CompCand {
                l_real: best_l,
                tag: format!("dp1G_{}", g.tag),
                blocks: blks,
            });
        }
    }

    // Collect top fitting gadgets by surplus for Templates 2, 3, 4
    let mut scored_fit: Vec<(f64, usize)> = Vec::new();
    for (gi, g) in gadgets.iter().enumerate() {
        if g.w <= l_cap + 1e-9 && g.h <= l_cap + 1e-9 && g.excess >= 1 {
            let fw = (g.w + 1e-9).floor();
            let top_cap = (l_cap - g.h + 1e-9).floor().max(0.0);
            let col_val = g.m as f64 + fw * top_cap;
            let surp = col_val - g.w * (k_ref as f64);
            scored_fit.push((surp, gi));
        }
    }
    scored_fit.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

    // Build true-gain fractional-matched stratified strip pools (reject fake 0.98-wide strips!)
    let frac_cap = l_cap - k_ref as f64;
    let true_gain = |g: &RectGadget| -> i32 {
        let cols_used = k_ref as i32 - ((l_cap - g.w + 1e-9).floor().max(0.0) as i32);
        let rows_used = k_ref as i32 - ((l_cap - g.h + 1e-9).floor().max(0.0) as i32);
        g.m as i32 - cols_used * rows_used
    };

    let mut v_strip_pool: Vec<usize> = Vec::new();
    let mut v_seen: HashSet<usize> = HashSet::new();
    for wb in 3..=16usize {
        let mut bucket: Vec<(i32, f64, usize)> = (0..gadgets.len())
            .filter_map(|gi| {
                let g = &gadgets[gi];
                let fw_g = g.w - g.w.floor();
                if g.w.floor() as usize == wb
                    && g.w <= 0.58 * l_cap
                    && g.h >= 0.35 * l_cap
                    && g.h <= l_cap + 1e-6
                    && fw_g <= frac_cap + 0.05
                {
                    let tg = true_gain(g);
                    if tg >= 1 {
                        let dens = g.m as f64 / (g.w * g.h).max(1.0);
                        return Some((tg, dens, gi));
                    }
                }
                None
            })
            .collect();
        bucket.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.partial_cmp(&a.1).unwrap()));
        for &(_, _, gi) in bucket.iter().take(14) {
            if v_seen.insert(gi) {
                v_strip_pool.push(gi);
            }
        }
    }
    v_strip_pool.truncate(180);

    let mut h_strip_pool: Vec<usize> = Vec::new();
    let mut h_seen: HashSet<usize> = HashSet::new();
    for hb in 3..=16usize {
        let mut bucket: Vec<(i32, f64, usize)> = (0..gadgets.len())
            .filter_map(|gi| {
                let g = &gadgets[gi];
                let fh_g = g.h - g.h.floor();
                if g.h.floor() as usize == hb
                    && g.h <= 0.58 * l_cap
                    && g.w >= 0.35 * l_cap
                    && g.w <= l_cap + 1e-6
                    && fh_g <= frac_cap + 0.05
                {
                    let tg = true_gain(g);
                    if tg >= 1 {
                        let dens = g.m as f64 / (g.w * g.h).max(1.0);
                        return Some((tg, dens, gi));
                    }
                }
                None
            })
            .collect();
        bucket.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.partial_cmp(&a.1).unwrap()));
        for &(_, _, gi) in bucket.iter().take(14) {
            if h_seen.insert(gi) {
                h_strip_pool.push(gi);
            }
        }
    }
    h_strip_pool.truncate(180);

    // Template 2: 2-Gadget Fault-Line Strip (W1 + W2 <= L_cap)
    let mut t2_pool: Vec<usize> = v_strip_pool.clone();
    for &(_, gi) in scored_fit.iter().take(60) {
        if v_seen.insert(gi) {
            t2_pool.push(gi);
        }
    }
    t2_pool.truncate(240);
    for a in 0..t2_pool.len() {
        let g1 = &gadgets[t2_pool[a]];
        let fw1 = (g1.w + 1e-9).floor() as usize;
        let top1_max = (l_cap - g1.h + 1e-9).floor().max(0.0) as usize;
        for b in a..t2_pool.len() {
            let g2 = &gadgets[t2_pool[b]];
            let wsum = g1.w + g2.w;
            if wsum > l_cap + 1e-9 {
                continue;
            }
            let fw2 = (g2.w + 1e-9).floor() as usize;
            let top2_max = (l_cap - g2.h + 1e-9).floor().max(0.0) as usize;
            let rem_cols = (l_cap - wsum + 1e-9).floor().max(0.0) as usize;
            let base = g1.m + g2.m + fw1 * top1_max + fw2 * top2_max;
            if base + rem_cols * k_ref < n {
                continue;
            }
            let l_real = (wsum + rem_cols as f64)
                .max(g1.h + top1_max as f64)
                .max(g2.h + top2_max as f64);
            if l_real > l_cap + 1e-9 {
                continue;
            }
            let k_eff = (l_real + 1e-9).floor() as usize;
            if base + rem_cols * k_eff < n {
                continue;
            }
            let mut blks = vec![
                BlockPlace {
                    ox: 0.0,
                    oy: 0.0,
                    w_box: g1.w,
                    h_box: g1.h,
                    gadget_idx: Some(t2_pool[a]),
                },
                BlockPlace {
                    ox: g1.w,
                    oy: 0.0,
                    w_box: g2.w,
                    h_box: g2.h,
                    gadget_idx: Some(t2_pool[b]),
                },
            ];
            if top1_max > 0 && fw1 > 0 {
                blks.push(BlockPlace {
                    ox: 0.0,
                    oy: g1.h,
                    w_box: fw1 as f64,
                    h_box: top1_max as f64,
                    gadget_idx: None,
                });
            }
            if top2_max > 0 && fw2 > 0 {
                blks.push(BlockPlace {
                    ox: g1.w,
                    oy: g2.h,
                    w_box: fw2 as f64,
                    h_box: top2_max as f64,
                    gadget_idx: None,
                });
            }
            if rem_cols > 0 {
                blks.push(BlockPlace {
                    ox: wsum,
                    oy: 0.0,
                    w_box: rem_cols as f64,
                    h_box: k_eff as f64,
                    gadget_idx: None,
                });
            }
            cands.push(CompCand {
                l_real,
                tag: format!("dp2S_{}+{}", g1.donor_n, g2.donor_n),
                blocks: blks,
            });
        }
    }

    // Template 3: Exact 2x2 Fault-Line Grid (x = cx, y = cy)
    for &l_ref in &[l_ref_tight, l_cap] {
        let mut cuts_x: Vec<f64> = Vec::new();
        let mut cuts_y: Vec<f64> = Vec::new();
        for &(_, gi) in scored_fit.iter().take(120) {
            let g = &gadgets[gi];
            if g.w >= 2.5 && g.w <= l_ref - 2.5 {
                cuts_x.push(g.w);
                cuts_x.push(l_ref - g.w);
            }
            if g.h >= 2.5 && g.h <= l_ref - 2.5 {
                cuts_y.push(g.h);
                cuts_y.push(l_ref - g.h);
            }
        }
        // Add integer cuts from both walls
        let mut ic = 3.0;
        while ic <= l_ref - 2.5 {
            cuts_x.push(ic);
            cuts_x.push(l_ref - ic);
            cuts_y.push(ic);
            cuts_y.push(l_ref - ic);
            ic += 1.0;
        }
        let dedup_cuts = |mut v: Vec<f64>| -> Vec<f64> {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut out: Vec<f64> = Vec::new();
            for c in v {
                if out.last().map(|&p| (c - p).abs() > 0.015).unwrap_or(true) {
                    out.push(c);
                }
            }
            out.truncate(72);
            out
        };
        let cx_list = dedup_cuts(cuts_x);
        let cy_list = dedup_cuts(cuts_y);

        for &cx in &cx_list {
            for &cy in &cy_list {
                let rx = l_ref - cx;
                let ry = l_ref - cy;
                let (m00, g00, w00, h00) = gidx.best_fit(cx, cy);
                let (m10, g10, w10, h10) = gidx.best_fit(rx, cy);
                let (m01, g01, w01, h01) = gidx.best_fit(cx, ry);
                let (m11, g11, w11, h11) = gidx.best_fit(rx, ry);
                let tot = m00 + m10 + m01 + m11;
                if tot < n {
                    continue;
                }
                let wl = w00.max(w01);
                let wr = w10.max(w11);
                let hb = h00.max(h10);
                let ht = h01.max(h11);
                let l_real = (wl + wr).max(hb + ht);
                if l_real <= l_cap + 1e-9 {
                    let blks = vec![
                        BlockPlace { ox: 0.0, oy: 0.0, w_box: cx, h_box: cy, gadget_idx: g00 },
                        BlockPlace { ox: wl, oy: 0.0, w_box: rx, h_box: cy, gadget_idx: g10 },
                        BlockPlace { ox: 0.0, oy: hb, w_box: cx, h_box: ry, gadget_idx: g01 },
                        BlockPlace { ox: wl, oy: hb, w_box: rx, h_box: ry, gadget_idx: g11 },
                    ];
                    cands.push(CompCand {
                        l_real,
                        tag: format!("dp2x2_{:.1}_{:.1}", cx, cy),
                        blocks: blks,
                    });
                }
            }
        }
    }

    // Template 4A: Non-Guillotine 2-Strip L-Shape
    // G1 at top-left [0, w1] x [L_ref - h1, L_ref]
    // G2 at bottom-right [L_ref - w2, L_ref] x [0, h2]
    // Disjoint when h1 + h2 <= L_ref and w1 + w2 > L_ref (non-guillotine!).
    let mut t4_pool: Vec<usize> = v_strip_pool.clone();
    let mut t4_seen: HashSet<usize> = t4_pool.iter().copied().collect();
    for &gi in &h_strip_pool {
        if t4_seen.insert(gi) {
            t4_pool.push(gi);
        }
    }
    {
        let mut v: Vec<(i32, f64, usize)> = scored_fit
            .iter()
            .map(|&(s, gi)| (gadgets[gi].excess, s, gi))
            .collect();
        v.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.partial_cmp(&a.1).unwrap()));
        for (_, _, gi) in v.into_iter().take(40) {
            if t4_seen.insert(gi) {
                t4_pool.push(gi);
            }
        }
    }
    t4_pool.truncate(240);
    for &i1 in &t4_pool {
        let g1 = &gadgets[i1];
        for &i2 in &t4_pool {
            let g2 = &gadgets[i2];
            if g1.h + g2.h > l_cap + 1e-9 || g1.w + g2.w <= l_cap - 1e-9 {
                continue;
            }
            let l_ref = l_cap;
            let bl_w = l_ref - g2.w;
            let bl_h = g2.h;
            let tr_w = l_ref - g1.w;
            let tr_h = l_ref - g2.h;
            let ml_w = g1.w;
            let ml_h = l_ref - g1.h - g2.h;

            let (m_bl, g_bl, w_bl, h_bl) = gidx.best_fit(bl_w, bl_h);
            let (m_tr, g_tr, w_tr, h_tr) = gidx.best_fit(tr_w, tr_h);
            let (m_ml, g_ml, w_ml, h_ml) = gidx.best_fit(ml_w, ml_h);
            let tot = g1.m + g2.m + m_bl + m_tr + m_ml;
            if tot < n {
                continue;
            }
            // Exact tight horizontal/vertical bounds without shifting across seams
            let y_mid = h_bl.max(g2.h);
            let y_g1 = y_mid + h_ml;
            let x_g2 = w_bl;
            let x_tr = g1.w.max(w_ml);
            let l_real = (x_g2 + g2.w)
                .max(x_tr + w_tr)
                .max(y_g1 + g1.h)
                .max(y_mid + h_tr);
            if l_real <= l_cap + 1e-9 {
                let mut blks = vec![
                    BlockPlace { ox: 0.0, oy: y_g1, w_box: g1.w, h_box: g1.h, gadget_idx: Some(i1) },
                    BlockPlace { ox: x_g2, oy: 0.0, w_box: g2.w, h_box: g2.h, gadget_idx: Some(i2) },
                ];
                if m_bl > 0 {
                    blks.push(BlockPlace { ox: 0.0, oy: 0.0, w_box: bl_w, h_box: bl_h, gadget_idx: g_bl });
                }
                if m_tr > 0 {
                    blks.push(BlockPlace { ox: x_tr, oy: y_mid, w_box: tr_w, h_box: tr_h, gadget_idx: g_tr });
                }
                if m_ml > 0 {
                    blks.push(BlockPlace { ox: 0.0, oy: y_mid, w_box: ml_w, h_box: ml_h, gadget_idx: g_ml });
                }
                cands.push(CompCand {
                    l_real,
                    tag: format!("dpNG_{}+{}", g1.donor_n, g2.donor_n),
                    blocks: blks,
                });
            }
        }
    }

    // Template 4B: Opposite/Pinwheel strips around an upright core
    let mut pin_pool: Vec<usize> = v_strip_pool
        .iter()
        .copied()
        .filter(|&gi| {
            let g = &gadgets[gi];
            g.w <= 0.48 * l_cap && g.h <= 0.85 * l_cap
        })
        .take(64)
        .collect();
    if pin_pool.len() < 16 {
        for &gi in &t4_pool {
            let g = &gadgets[gi];
            if g.excess >= 1 && g.w <= 0.48 * l_cap && g.h <= 0.85 * l_cap && !pin_pool.contains(&gi) {
                pin_pool.push(gi);
                if pin_pool.len() >= 48 {
                    break;
                }
            }
        }
    }
    for a in 0..pin_pool.len() {
        let g1 = &gadgets[pin_pool[a]];
        for b in a..pin_pool.len() {
            let g2 = &gadgets[pin_pool[b]];
            // Left strip g1 at [0, g1.w] x [0, g1.h], Right strip g2 at [L_ref-g2.w, L_ref] x [L_ref-g2.h, L_ref]
            if g1.w + g2.w > l_cap - 1.0 {
                continue;
            }
            let l_ref = l_cap;
            let cw = l_ref - g1.w - g2.w;
            let tl_h = l_ref - g1.h;
            let br_h = l_ref - g2.h;
            let (m_c, g_c, w_c, h_c) = gidx.best_fit(cw, l_ref);
            let (m_tl, g_tl, w_tl, h_tl) = gidx.best_fit(g1.w, tl_h);
            let (m_br, g_br, w_br, h_br) = gidx.best_fit(g2.w, br_h);
            if g1.m + g2.m + m_c + m_tl + m_br < n {
                continue;
            }
            let x_c = g1.w.max(w_tl);
            let x_r = x_c + w_c;
            let l_real = (x_r + g2.w.max(w_br))
                .max(g1.h + h_tl)
                .max(h_br + g2.h)
                .max(h_c);
            if l_real <= l_cap + 1e-9 {
                let mut blks = vec![
                    BlockPlace { ox: 0.0, oy: 0.0, w_box: g1.w, h_box: g1.h, gadget_idx: Some(pin_pool[a]) },
                    BlockPlace { ox: x_r, oy: h_br, w_box: g2.w, h_box: g2.h, gadget_idx: Some(pin_pool[b]) },
                ];
                if m_c > 0 {
                    blks.push(BlockPlace { ox: x_c, oy: 0.0, w_box: cw, h_box: l_ref, gadget_idx: g_c });
                }
                if m_tl > 0 {
                    blks.push(BlockPlace { ox: 0.0, oy: g1.h, w_box: g1.w, h_box: tl_h, gadget_idx: g_tl });
                }
                if m_br > 0 {
                    blks.push(BlockPlace { ox: x_r, oy: 0.0, w_box: g2.w, h_box: br_h, gadget_idx: g_br });
                }
                cands.push(CompCand {
                    l_real,
                    tag: format!("dpLR_{}+{}", g1.donor_n, g2.donor_n),
                    blocks: blks,
                });
            }
        }
    }

    // Template 4C: Explicit 2-Band L-Corner Packing (both bottom-arm and top-arm orientations!)
    let v_strips: Vec<usize> = v_strip_pool.iter().copied().take(80).collect();
    let h_strips: Vec<usize> = h_strip_pool.iter().copied().take(80).collect();

    for &iv in &v_strips {
        let gv = &gadgets[iv];
        for &ih in &h_strips {
            let gh = &gadgets[ih];
            if gv.w + gh.w <= l_cap + 1e-9 && gv.h + gh.h <= l_cap + 1e-9 {
                let l_ref = l_cap;
                let (m_bl, g_bl, w_bl, h_bl) = gidx.best_fit(gv.w, gh.h);
                let (m_tr, g_tr, w_tr, h_tr) = gidx.best_fit(l_ref - gv.w, l_ref - gh.h);
                if gv.m + gh.m + m_bl + m_tr >= n {
                    let x_mid = gv.w.max(w_bl);
                    let y_mid = gh.h.max(h_bl);
                    let l_real = (x_mid + gh.w.max(w_tr)).max(y_mid + gv.h.max(h_tr));
                    if l_real <= l_cap + 1e-9 {
                        // Orientation 1: gv top-left, gh bottom-right
                        let mut blks = vec![
                            BlockPlace { ox: 0.0, oy: y_mid, w_box: gv.w, h_box: gv.h, gadget_idx: Some(iv) },
                            BlockPlace { ox: x_mid, oy: 0.0, w_box: gh.w, h_box: gh.h, gadget_idx: Some(ih) },
                        ];
                        if m_bl > 0 {
                            blks.push(BlockPlace { ox: 0.0, oy: 0.0, w_box: gv.w, h_box: gh.h, gadget_idx: g_bl });
                        }
                        if m_tr > 0 {
                            blks.push(BlockPlace { ox: x_mid, oy: y_mid, w_box: l_ref - gv.w, h_box: l_ref - gh.h, gadget_idx: g_tr });
                        }
                        cands.push(CompCand {
                            l_real,
                            tag: format!("dp2L_{}+{}", gv.donor_n, gh.donor_n),
                            blocks: blks,
                        });
                        // Orientation 2: gv bottom-left, gh top-right (y = l_ref - h2)
                        let y_gh = gv.h.max(h_tr);
                        let mut blks2 = vec![
                            BlockPlace { ox: 0.0, oy: 0.0, w_box: gv.w, h_box: gv.h, gadget_idx: Some(iv) },
                            BlockPlace { ox: x_mid, oy: y_gh, w_box: gh.w, h_box: gh.h, gadget_idx: Some(ih) },
                        ];
                        if m_bl > 0 {
                            blks2.push(BlockPlace { ox: 0.0, oy: y_gh, w_box: gv.w, h_box: gh.h, gadget_idx: g_bl });
                        }
                        if m_tr > 0 {
                            blks2.push(BlockPlace { ox: x_mid, oy: 0.0, w_box: l_ref - gv.w, h_box: l_ref - gh.h, gadget_idx: g_tr });
                        }
                        let l_real2 = (x_mid + gh.w.max(w_tr)).max(y_gh + gh.h.max(h_bl));
                        if l_real2 <= l_cap + 1e-9 {
                            cands.push(CompCand {
                                l_real: l_real2,
                                tag: format!("dp2L_{}+{}", gv.donor_n, gh.donor_n),
                                blocks: blks2,
                            });
                        }
                    }
                }
            }
            // Non-guillotine L-overlap: gv anchored at top-left [0, w1]x[L-h1, L], gh at bottom-right [L-w2, L]x[0, h2]
            if (gv.w + gh.w <= l_cap + 1e-9 || gv.h + gh.h <= l_cap + 1e-9)
                && !(gv.w + gh.w <= l_cap + 1e-9 && gv.h + gh.h <= l_cap + 1e-9)
            {
                let l_ref = l_cap;
                let (bl_w, bl_h, tr_w, tr_h) = (l_ref - gh.w, l_ref - gv.h, l_ref - gv.w, l_ref - gh.h);
                if bl_w >= 0.0 && bl_h >= 0.0 && tr_w >= 0.0 && tr_h >= 0.0 {
                    let (m_bl, g_bl, w_bl, h_bl) = gidx.best_fit(bl_w, bl_h);
                    let (m_tr, g_tr, w_tr, h_tr) = gidx.best_fit(tr_w, tr_h);
                    if gv.m + gh.m + m_bl + m_tr >= n {
                        let y_gv = h_bl;
                        let x_gh = w_bl;
                        let y_tr = gh.h;
                        let x_tr = gv.w;
                        let l_real = (x_gh + gh.w)
                            .max(x_tr + w_tr)
                            .max(y_gv + gv.h)
                            .max(y_tr + h_tr);
                        // Ensure gv & gh themselves are disjoint
                        let sep_x = x_gh >= gv.w - 1e-9;
                        let sep_y = y_gv >= gh.h - 1e-9;
                        if (sep_x || sep_y) && l_real <= l_cap + 1e-9 {
                            let mut blks = vec![
                                BlockPlace { ox: 0.0, oy: y_gv, w_box: gv.w, h_box: gv.h, gadget_idx: Some(iv) },
                                BlockPlace { ox: x_gh, oy: 0.0, w_box: gh.w, h_box: gh.h, gadget_idx: Some(ih) },
                            ];
                            if m_bl > 0 {
                                blks.push(BlockPlace { ox: 0.0, oy: 0.0, w_box: bl_w, h_box: bl_h, gadget_idx: g_bl });
                            }
                            if m_tr > 0 {
                                blks.push(BlockPlace { ox: x_tr, oy: y_tr, w_box: tr_w, h_box: tr_h, gadget_idx: g_tr });
                            }
                            cands.push(CompCand {
                                l_real,
                                tag: format!("dp2L_{}+{}", gv.donor_n, gh.donor_n),
                                blocks: blks,
                            });
                        }
                    }
                }
            }
        }
    }

    cands.sort_by(|a, b| a.l_real.partial_cmp(&b.l_real).unwrap());
    // Diversify selection across templates so dp1G/dp2x2 cannot drown out dp2S/dpNG/dpLR/dp2L
    let mut out: Vec<(Packing, f64, String)> = Vec::new();
    let mut seen: HashSet<(String, i64)> = HashSet::new();
    let mut tpl_cnt: HashMap<&str, usize> = HashMap::new();
    let per_tpl_cap = (top_k / 2).max(3);
    for c in cands {
        if out.len() >= top_k {
            break;
        }
        let tpl = if c.tag.starts_with("dp2L") {
            "dp2L"
        } else if c.tag.starts_with("dpNG") {
            "dpNG"
        } else if c.tag.starts_with("dpLR") {
            "dpLR"
        } else if c.tag.starts_with("dp2S") {
            "dp2S"
        } else if c.tag.starts_with("dp2x2") {
            "dp2x2"
        } else {
            "dp1G"
        };
        if *tpl_cnt.get(tpl).unwrap_or(&0) >= per_tpl_cap {
            continue;
        }
        let key = (c.tag.clone(), (c.l_real * 1e6).round() as i64);
        if !seen.insert(key) {
            continue;
        }
        if let Some((p, l_real)) = assemble_and_trim(&c.blocks, gadgets, n) {
            if l_real <= l_cap + 1e-9 {
                *tpl_cnt.entry(tpl).or_insert(0) += 1;
                out.push((p, l_real, c.tag));
            }
        }
    }
    out
}

pub fn run_fault_dp(
    store_dir: &Path,
    extra_csvs: Option<&Path>,
    target_ns: &[usize],
    near_margin: f64,
    top_k: usize,
    stretch_top: usize,
    threads: usize,
    out_jsonl: &Path,
) -> Result<(), String> {
    run_fault_dp_with_extra_gadgets(
        store_dir,
        extra_csvs,
        target_ns,
        near_margin,
        top_k,
        stretch_top,
        Vec::new(),
        threads,
        out_jsonl,
    )
}

pub fn run_fault_dp_with_extra_gadgets(
    store_dir: &Path,
    extra_csvs: Option<&Path>,
    target_ns: &[usize],
    near_margin: f64,
    top_k: usize,
    stretch_top: usize,
    extra_gadgets: Vec<RectGadget>,
    threads: usize,
    out_jsonl: &Path,
) -> Result<(), String> {
    let t0 = Instant::now();
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build_global()
        .ok();

    let store = load_all_store(store_dir);
    let mut store_l = vec![f64::INFINITY; 1001];
    let mut raw_gadgets: Vec<RectGadget> = Vec::new();
    let mut donor_count = 0usize;

    for n in 1..=1000usize {
        if let Some((ref p, l)) = store[n] {
            store_l[n] = l;
            harvest_from_packing(p, "", &mut raw_gadgets);
            donor_count += 1;
        }
    }
    let mut extra_count = 0usize;
    if let Some(dir) = extra_csvs {
        let extras = load_extra_csv_packings(dir, &store_l);
        extra_count = extras.len();
        for (p, tag) in &extras {
            harvest_from_packing(p, tag, &mut raw_gadgets);
        }
    }
    let n_extra_g = extra_gadgets.len();
    raw_gadgets.extend(extra_gadgets);
    let n_harvested = raw_gadgets.len();
    let pareto_pre = pareto_prune_gadgets(raw_gadgets);
    let n_pareto_pre = pareto_pre.len();
    println!(
        "fault-dp Phase A (harvest): donors={} extra={} synth_g={} harvested={} pareto={} dt={:.2}s",
        donor_count,
        extra_count,
        n_extra_g,
        n_harvested,
        n_pareto_pre,
        t0.elapsed().as_secs_f64()
    );

    // Phase B: Rectangular Contact-LP Stretch
    let t1 = Instant::now();
    let (stretched, str_tried, str_ok) = if stretch_top > 0 {
        stretch_gadgets(&pareto_pre, stretch_top)
    } else {
        (Vec::new(), 0, 0)
    };
    let mut combined = pareto_pre;
    combined.extend(stretched);
    let gadgets = pareto_prune_gadgets(combined);
    let new_pareto = gadgets.len().saturating_sub(n_pareto_pre);
    println!(
        "fault-dp Phase B (stretch): stretch_tried={} stretch_ok={} pareto_final={} (net {:+}) dt={:.2}s",
        str_tried,
        str_ok,
        gadgets.len(),
        gadgets.len() as i64 - n_pareto_pre as i64,
        t1.elapsed().as_secs_f64()
    );

    // Phase C: Multi-Template Fault-Line Composition
    let t2 = Instant::now();
    let gidx = GadgetIndex::new(&gadgets);
    let valid_ns: Vec<usize> = target_ns
        .iter()
        .copied()
        .filter(|&n| (15..=1000).contains(&n) && store_l[n].is_finite())
        .collect();

    let comp_res: Vec<(usize, f64, Vec<(Packing, f64, String)>)> = valid_ns
        .par_iter()
        .map(|&n| {
            let cur_l = store_l[n];
            let hits = compose_for_n(n, cur_l, near_margin, top_k, &gadgets, &gidx);
            (n, cur_l, hits)
        })
        .collect();

    let mut raw_win_ns = 0usize;
    let mut near_ns = 0usize;
    let mut total_emitted = 0usize;
    let mut tpl_totals: HashMap<&str, usize> = HashMap::new();
    let _ = new_pareto;

    for (n, cur_l, hits) in comp_res {
        if hits.is_empty() {
            continue;
        }
        let best_l = hits[0].1;
        if best_l < cur_l - 1e-11 {
            raw_win_ns += 1;
            eprintln!(
                "[fault-dp RAW WIN n={:4}] cur={:.8} -> {:.8} (delta={:+.3e}) via {} ({} cands)",
                n, cur_l, best_l, best_l - cur_l, hits[0].2, hits.len()
            );
        } else {
            near_ns += 1;
        }
        for (p, _, tag) in hits {
            let tpl = if tag.starts_with("dp2L") {
                "dp2L"
            } else if tag.starts_with("dpNG") {
                "dpNG"
            } else if tag.starts_with("dpLR") {
                "dpLR"
            } else if tag.starts_with("dp2S") {
                "dp2S"
            } else if tag.starts_with("dp2x2") {
                "dp2x2"
            } else {
                "dp1G"
            };
            *tpl_totals.entry(tpl).or_insert(0) += 1;
            let cand = p.to_candidate_record_verbatim(&tag);
            append_candidate_jsonl(out_jsonl, &cand)?;
            total_emitted += 1;
        }
    }

    println!(
        "fault-dp Phase C (compose): targets={} raw_win_ns={} near_ns={} emitted={} [dp1G={} dp2S={} dp2x2={} dpNG={} dpLR={} dp2L={}] dt={:.2}s total={:.2}s",
        valid_ns.len(),
        raw_win_ns,
        near_ns,
        total_emitted,
        tpl_totals.get("dp1G").copied().unwrap_or(0),
        tpl_totals.get("dp2S").copied().unwrap_or(0),
        tpl_totals.get("dp2x2").copied().unwrap_or(0),
        tpl_totals.get("dpNG").copied().unwrap_or(0),
        tpl_totals.get("dpLR").copied().unwrap_or(0),
        tpl_totals.get("dp2L").copied().unwrap_or(0),
        t2.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
