use crate::dd_sat::{center_packing, certify_dd_and_dilate};
use crate::geom::measure_side;
use crate::model::{Packing, Square};
use crate::slp::slp_polish;
use std::path::Path;

/// Load all available store packings 1..=1000 into a Vec indexed by n (slot 0 unused).
pub fn load_all_store(store_dir: &Path) -> Vec<Option<(Packing, f64)>> {
    let mut out: Vec<Option<(Packing, f64)>> = vec![None; 1001];
    for n in 1..=1000usize {
        if let Ok(pair) = Packing::load_from_store_dir(store_dir, n) {
            out[n] = Some(pair);
        }
    }
    out
}

/// Add an upright L-shaped border around packing `p` (side L), producing
/// `n' = n + 2*k + 1` squares at side `L' = L + 1 + 2*gap`, where `k = floor(L)`.
pub fn apply_l_border(p: &Packing, gap: f64) -> Option<(Packing, f64)> {
    let mut inner = p.clone();
    inner.canonicalize();
    let l = measure_side(&inner);
    let k = l.floor() as usize;
    if k == 0 {
        return None;
    }
    let n_new = inner.n + 2 * k + 1;
    if n_new > 1000 {
        return None;
    }
    let mut sqs = inner.squares;
    let b_pos = l + 0.5 + gap;
    let step = 1.0 + gap * 0.25;
    // Right border: k upright squares
    for j in 0..k {
        sqs.push(Square {
            x: b_pos,
            y: 0.5 + j as f64 * step,
            angle: 0.0,
        });
    }
    // Top border: k upright squares
    for i in 0..k {
        sqs.push(Square {
            x: 0.5 + i as f64 * step,
            y: b_pos,
            angle: 0.0,
        });
    }
    // Top-right corner square
    sqs.push(Square {
        x: b_pos,
        y: b_pos,
        angle: 0.0,
    });
    let mut out = Packing {
        n: n_new,
        squares: sqs,
    };
    center_packing(&mut out);
    let l_out = certify_dd_and_dilate(&mut out, 1.5e-13).ok()?;
    Some((out, l_out))
}

/// Try 4-corner window cuts of side `S = L - 1 + tol` and interior fault-line upright strip removals.
pub fn apply_window_peel_and_fault_strips(p: &Packing, best_l: &[f64]) -> Vec<(Packing, f64, String)> {
    let mut base = p.clone();
    base.canonicalize();
    let l = measure_side(&base);
    if l < 2.5 {
        return Vec::new();
    }
    let mut hits: Vec<(Packing, f64, String)> = Vec::new();
    let tol = 1e-4;
    let s_win = l - 1.0 + tol;

    // Pass A: 4-corner window cuts
    let windows = [
        (0.0, 0.0, "BL"),
        (l - s_win, 0.0, "BR"),
        (0.0, l - s_win, "TL"),
        (l - s_win, l - s_win, "TR"),
    ];
    for (ox, oy, label) in windows {
        let mut kept = Vec::new();
        for &sq in &base.squares {
            let r = 0.5 * (sq.angle.cos().abs() + sq.angle.sin().abs());
            if sq.x - r >= ox - 1e-12
                && sq.x + r <= ox + s_win + 1e-12
                && sq.y - r >= oy - 1e-12
                && sq.y + r <= oy + s_win + 1e-12
            {
                kept.push(sq);
            }
        }
        let m = kept.len();
        if m >= 1 && m < base.n && s_win < best_l[m] + 1e-3 {
            let mut cand = Packing {
                n: m,
                squares: kept,
            };
            let lc_est = measure_side(&cand);
            if lc_est < best_l[m] - 1e-12 {
                center_packing(&mut cand);
                if let Ok(lc) = certify_dd_and_dilate(&mut cand, 1.5e-13) {
                    if lc < best_l[m] - 1e-12 {
                        hits.push((cand, lc, format!("rust_peel_{}(from={})", label, base.n)));
                    }
                }
            }
        }
    }

    // Pass B: Interior fault-line unit-strip removal (one vertical + one horizontal upright strip)
    let v_strips = find_removable_strips(&base.squares, l, true);
    let h_strips = find_removable_strips(&base.squares, l, false);
    for &(xa, xb) in &v_strips {
        for &(ya, yb) in &h_strips {
            let w = xb - xa;
            let h = yb - ya;
            let est_l = (l - w).max(l - h);
            let mut kept_cnt = 0usize;
            for &sq in &base.squares {
                if !((sq.x > xa && sq.x < xb) || (sq.y > ya && sq.y < yb)) {
                    kept_cnt += 1;
                }
            }
            if kept_cnt == 0 || kept_cnt >= base.n || est_l >= best_l[kept_cnt] - 1e-12 {
                continue;
            }
            let mut kept = Vec::with_capacity(kept_cnt);
            for &sq in &base.squares {
                if (sq.x > xa && sq.x < xb) || (sq.y > ya && sq.y < yb) {
                    continue;
                }
                let nx = if sq.x >= xb { sq.x - w } else { sq.x };
                let ny = if sq.y >= yb { sq.y - h } else { sq.y };
                kept.push(Square {
                    x: nx,
                    y: ny,
                    angle: sq.angle,
                });
            }
            let mut cand = Packing {
                n: kept.len(),
                squares: kept,
            };
            center_packing(&mut cand);
            if let Ok(lc) = certify_dd_and_dilate(&mut cand, 1.5e-13) {
                if lc < best_l[cand.n] - 1e-12 {
                    hits.push((cand, lc, format!("rust_fault_strip(from={})", base.n)));
                }
            }
        }
    }
    hits
}

fn find_removable_strips(squares: &[Square], l: f64, vertical: bool) -> Vec<(f64, f64)> {
    let mut intervals: Vec<(f64, f64)> = squares
        .iter()
        .map(|s| {
            let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
            let c = if vertical { s.x } else { s.y };
            (c - r, c + r)
        })
        .collect();
    intervals.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

    let mut cuts = vec![0.0];
    let mut cur_max = -1.0f64;
    for &(lo, hi) in &intervals {
        if cur_max >= 0.0 && lo >= cur_max - 1e-7 {
            let mid = 0.5 * (cur_max + lo);
            if mid > 1e-4 && mid < l - 1e-4 {
                cuts.push(mid);
            }
        }
        if hi > cur_max {
            cur_max = hi;
        }
    }
    cuts.push(l);

    let mut strips = Vec::new();
    for w in cuts.windows(2) {
        let a = w[0];
        let b = w[1];
        if b - a < 0.999 || b - a > 1.05 {
            continue;
        }
        let all_upright = squares.iter().all(|s| {
            let c = if vertical { s.x } else { s.y };
            if c > a && c < b {
                s.angle.abs() < 0.01
            } else {
                true
            }
        });
        if all_upright {
            strips.push((a, b));
        }
    }
    strips
}

/// Drop the single square with lowest active contact degree (for monotone n -> n-1 deletion).
pub fn delete_one_min_degree(p: &Packing) -> Option<(Packing, f64)> {
    if p.n <= 1 {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_deg = usize::MAX;
    for i in 0..p.n {
        let si = p.squares[i];
        let mut deg = 0usize;
        for j in 0..p.n {
            if i == j {
                continue;
            }
            let sj = p.squares[j];
            let dx = sj.x - si.x;
            let dy = sj.y - si.y;
            if dx * dx + dy * dy <= 2.1 {
                if crate::geom::sat_overlap_exact(si, sj, 1.01) > 0.0 {
                    deg += 1;
                }
            }
        }
        if deg < best_deg {
            best_deg = deg;
            best_idx = i;
        }
    }
    let mut sqs = Vec::with_capacity(p.n - 1);
    for (i, &s) in p.squares.iter().enumerate() {
        if i != best_idx {
            sqs.push(s);
        }
    }
    let mut out = Packing {
        n: p.n - 1,
        squares: sqs,
    };
    center_packing(&mut out);
    let l_out = certify_dd_and_dilate(&mut out, 1.5e-13).ok()?;
    Some((out, l_out))
}

/// Sweep all 1,000 packings in `store_dir` applying monotone deletion, L-border extension,
/// 4-corner window peel, and fault-line upright strip removal. Returns all strict improvements.
pub fn run_full_closure(store_dir: &Path, polish_wins: bool) -> Vec<(Packing, f64, String)> {
    let all = load_all_store(store_dir);
    let mut best_l: Vec<f64> = vec![f64::INFINITY; 1001];
    for n in 1..=1000 {
        if let Some((_, l)) = &all[n] {
            best_l[n] = *l;
        }
    }
    let mut wins: Vec<(Packing, f64, String)> = Vec::new();
    let tol = 1e-12;

    fn try_accept(
        best_l: &mut [f64],
        wins: &mut Vec<(Packing, f64, String)>,
        cand: Packing,
        l_cand: f64,
        tag: String,
        polish_wins: bool,
        tol: f64,
    ) {
        let n = cand.n;
        if n == 0 || n > 1000 {
            return;
        }
        if l_cand < best_l[n] - tol {
            let (mut fp, mut fl) = (cand, l_cand);
            if polish_wins && n >= 4 {
                if let Some(res) = slp_polish(&fp, 1.5e-13) {
                    if res.l_side < fl {
                        fp = res.packing;
                        fl = res.l_side;
                    }
                }
            }
            if fl < best_l[n] - tol {
                eprintln!(
                    "[closure WIN n={:4}] {:.12} -> {:.12} (delta={:+.3e}) via {}",
                    n,
                    best_l[n],
                    fl,
                    fl - best_l[n],
                    tag
                );
                best_l[n] = fl;
                wins.push((fp, fl, tag));
            }
        }
    }

    for n in 1..=1000 {
        let Some((ref p, _)) = all[n] else { continue };
        // 1. Monotone deletion n -> n-1
        if n >= 2 && best_l[n] < best_l[n - 1] - tol {
            if let Some((dp, dl)) = delete_one_min_degree(p) {
                try_accept(&mut best_l, &mut wins, dp, dl, format!("rust_mono_del(from={})", n), polish_wins, tol);
            }
        }
        // 2. L-border extension n -> n + 2*floor(L) + 1
        if let Some((bp, bl)) = apply_l_border(p, 1e-10) {
            if bl < best_l[bp.n] - tol {
                try_accept(&mut best_l, &mut wins, bp, bl, format!("rust_l_border(from={})", n), polish_wins, tol);
            }
        }
        // 3. Window peel & fault strips
        for (wp, wl, tag) in apply_window_peel_and_fault_strips(p, &best_l) {
            if wl < best_l[wp.n] - tol {
                try_accept(&mut best_l, &mut wins, wp, wl, tag, polish_wins, tol);
            }
        }
    }
    wins
}
