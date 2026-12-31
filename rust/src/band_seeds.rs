use crate::closure::load_all_store;
use crate::geom::{bounding_box, sat_overlap_exact};
use crate::model::{normalize_angle, Packing, Square};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::f64::consts::FRAC_PI_4;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

const SEED_MAGIC: i32 = 0x53454544; // "SEED"

#[derive(Clone, Debug)]
pub struct SeedEntry {
    pub family: &'static str,
    pub dedup_key: String,
    pub tag: String,
    pub theta1: f64,
    pub theta2: f64,
    pub squares: Vec<Square>,
    pub sum_ov2: f64,
    pub max_ov: f64,
    pub wall_ov: f64,
    pub energy: f64,
}

#[derive(Serialize)]
struct SeedMetaRow {
    idx: usize,
    family: String,
    tag: String,
    theta1_deg: f64,
    theta2_deg: f64,
    sum_ov2: f64,
    max_ov: f64,
    wall_ov: f64,
    energy: f64,
}

#[inline]
fn sq_half_ext(angle: f64) -> f64 {
    let (sa, ca) = angle.sin_cos();
    0.5 * (ca.abs() + sa.abs())
}

/// Deterministic xorshift64 PRNG so seed generation is fully reproducible.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        lo + u * (hi - lo)
    }
}

/// Exact Hopcroft-Karp Maximum Independent Set on bipartite graph (A, B, adj[a] -> list of b).
pub fn bipartite_mis(na: usize, nb: usize, adj: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
    const INF: i32 = 1_000_000_000;
    let mut pair_u = vec![-1i32; na];
    let mut pair_v = vec![-1i32; nb];
    let mut dist = vec![0i32; na];
    let mut q = VecDeque::with_capacity(na + nb);

    loop {
        q.clear();
        let mut found = false;
        for u in 0..na {
            if pair_u[u] == -1 {
                dist[u] = 0;
                q.push_back(u);
            } else {
                dist[u] = INF;
            }
        }
        while let Some(u) = q.pop_front() {
            let du = dist[u] + 1;
            for &v in &adj[u] {
                let pu = pair_v[v];
                if pu == -1 {
                    found = true;
                } else if dist[pu as usize] == INF {
                    dist[pu as usize] = du;
                    q.push_back(pu as usize);
                }
            }
        }
        if !found {
            break;
        }
        // Iterative DFS to avoid stack overflow on large bands.
        let mut next_edge = vec![0usize; na];
        for start in 0..na {
            if pair_u[start] != -1 {
                continue;
            }
            let mut stack_u: Vec<usize> = vec![start];
            let mut stack_v: Vec<usize> = Vec::new();
            let mut augmented = false;
            while let Some(&u) = stack_u.last() {
                let ei = next_edge[u];
                if ei >= adj[u].len() {
                    dist[u] = INF;
                    stack_u.pop();
                    stack_v.pop();
                    continue;
                }
                next_edge[u] = ei + 1;
                let v = adj[u][ei];
                let pu = pair_v[v];
                if pu == -1 {
                    // Augment path
                    stack_v.push(v);
                    for k in 0..stack_u.len() {
                        let uu = stack_u[k];
                        let vv = stack_v[k];
                        pair_u[uu] = vv as i32;
                        pair_v[vv] = uu as i32;
                    }
                    augmented = true;
                    break;
                } else if dist[pu as usize] == dist[u] + 1 {
                    stack_v.push(v);
                    stack_u.push(pu as usize);
                }
            }
            let _ = augmented;
        }
    }

    // Konig's theorem: alternating reachability from unmatched U
    let mut vis_u = vec![false; na];
    let mut vis_v = vec![false; nb];
    q.clear();
    for u in 0..na {
        if pair_u[u] == -1 {
            vis_u[u] = true;
            q.push_back(u);
        }
    }
    while let Some(u) = q.pop_front() {
        for &v in &adj[u] {
            if !vis_v[v] && pair_u[u] != v as i32 {
                vis_v[v] = true;
                let pu = pair_v[v];
                if pu != -1 && !vis_u[pu as usize] {
                    vis_u[pu as usize] = true;
                    q.push_back(pu as usize);
                }
            }
        }
    }
    let keep_a = (0..na).filter(|&u| vis_u[u]).collect();
    let keep_b = (0..nb).filter(|&v| !vis_v[v]).collect();
    (keep_a, keep_b)
}

fn build_adj(a: &[Square], b: &[Square], side: f64) -> Vec<Vec<usize>> {
    let cell = 1.5f64;
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(b.len());
    for (j, sq) in b.iter().enumerate() {
        let gx = (sq.x / cell).floor() as i32;
        let gy = (sq.y / cell).floor() as i32;
        grid.entry((gx, gy)).or_default().push(j);
    }
    let mut adj = vec![Vec::new(); a.len()];
    for (i, sa) in a.iter().enumerate() {
        let gx = (sa.x / cell).floor() as i32;
        let gy = (sa.y / cell).floor() as i32;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = grid.get(&(gx + dx, gy + dy)) {
                    for &j in bucket {
                        let sb = b[j];
                        if (sa.x - sb.x).abs() < 1.48 * side && (sa.y - sb.y).abs() < 1.48 * side {
                            if sat_overlap_exact(*sa, sb, side) > 0.0 {
                                adj[i].push(j);
                            }
                        }
                    }
                }
            }
        }
    }
    adj
}

/// Solve w_lanes * cos(t) + sin(t) = W for larger angle t in (0.05, pi/4 - 0.01).
fn solve_theta(w_lanes: usize, w: f64) -> Option<f64> {
    let wl = w_lanes as f64;
    let r = wl.hypot(1.0);
    if w > r || w <= 0.0 {
        return None;
    }
    let phi = 1.0f64.atan2(wl);
    let t = phi + (w / r).clamp(-1.0, 1.0).acos();
    if t > 0.05 && t < FRAC_PI_4 - 0.01 {
        Some(t)
    } else {
        None
    }
}

/// Generate vertical wall-flush sheared band inside [x_lo, x_lo + w] x [y_lo, y_hi].
fn gen_v_band(
    x_lo: f64,
    w: f64,
    y_lo: f64,
    y_hi: f64,
    w_lanes: usize,
    theta: f64,
    sign: f64,
    y_phase: f64,
) -> Vec<Square> {
    let th = sign * theta;
    let (st, ct) = th.sin_cos();
    let r = 0.5 * (ct.abs() + st.abs());
    let w_used = (w_lanes as f64) * ct + st.abs();
    let x_off = x_lo + 0.5 * (w - w_used).max(0.0);
    let dy = 1.0 / ct;
    let j_min = ((-(w_lanes as f64) * st.abs() - 2.0) / dy).floor() as i32;
    let j_max = (((y_hi - y_lo) + (w_lanes as f64) * st.abs() + 2.0) / dy).ceil() as i32;
    let mut sqs = Vec::new();
    for j in j_min..=j_max {
        let yb = y_lo + (j as f64 + y_phase) * dy;
        for i in 0..w_lanes {
            let x = x_off + r + (i as f64) * ct;
            let y = yb + (i as f64) * st;
            if x - r >= x_lo - 1e-9
                && x + r <= x_lo + w + 1e-9
                && y - r >= y_lo - 1e-9
                && y + r <= y_hi + 1e-9
            {
                sqs.push(Square { x, y, angle: th });
            }
        }
    }
    sqs
}

/// Generate horizontal wall-flush sheared band inside [x_lo, x_hi] x [y_lo, y_lo + h].
fn gen_h_band(
    y_lo: f64,
    h: f64,
    x_lo: f64,
    x_hi: f64,
    w_lanes: usize,
    theta: f64,
    sign: f64,
    x_phase: f64,
) -> Vec<Square> {
    gen_v_band(y_lo, h, x_lo, x_hi, w_lanes, theta, -sign, x_phase)
        .into_iter()
        .map(|s| Square {
            x: s.y,
            y: s.x,
            angle: -s.angle,
        })
        .collect()
}

/// Center packing inside [0, l_box]^2 (preserving relative coords; no distortion).
fn center_in_box(sqs: &mut [Square], l_box: f64) {
    if sqs.is_empty() {
        return;
    }
    let (min_x, min_y, max_x, max_y) = bounding_box(sqs);
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let dx = 0.5 * l_box - cx;
    let dy = 0.5 * l_box - cy;
    for s in sqs.iter_mut() {
        s.x += dx;
        s.y += dy;
        s.angle = normalize_angle(s.angle);
    }
}

/// Homothetically scale center positions into [0, l_target]^2 while keeping unit squares unit-sized.
fn scale_centers_to_box(sqs: &mut [Square], l_target: f64) {
    if sqs.is_empty() {
        return;
    }
    let (min_x, min_y, max_x, max_y) = bounding_box(sqs);
    let w = max_x - min_x;
    let h = max_y - min_y;
    let l_cur = w.max(h);
    if l_cur <= 1e-9 {
        return;
    }
    let scale = if l_cur > l_target {
        l_target / l_cur
    } else {
        1.0
    };
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    let tc = 0.5 * l_target;
    for s in sqs.iter_mut() {
        s.angle = normalize_angle(s.angle);
        let r = sq_half_ext(s.angle);
        let nx = tc + (s.x - cx) * scale;
        let ny = tc + (s.y - cy) * scale;
        s.x = nx.clamp(r, (l_target - r).max(r));
        s.y = ny.clamp(r, (l_target - r).max(r));
    }
}

/// Compute (sum_ov2, max_ov, wall_ov, energy) using exact SAT against unit side=1.0.
fn eval_energy(sqs: &[Square], l_box: f64) -> (f64, f64, f64, f64) {
    let cell = 1.5f64;
    let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(sqs.len());
    let mut wall_ov2 = 0.0f64;
    let mut max_wall = 0.0f64;
    for (i, s) in sqs.iter().enumerate() {
        let r = sq_half_ext(s.angle);
        let vl = (r - s.x).max(0.0);
        let vr = (s.x + r - l_box).max(0.0);
        let vb = (r - s.y).max(0.0);
        let vt = (s.y + r - l_box).max(0.0);
        let w = vl.max(vr).max(vb).max(vt);
        if w > max_wall {
            max_wall = w;
        }
        wall_ov2 += vl * vl + vr * vr + vb * vb + vt * vt;
        let gx = (s.x / cell).floor() as i32;
        let gy = (s.y / cell).floor() as i32;
        grid.entry((gx, gy)).or_default().push(i);
    }

    let mut sum_ov2 = 0.0f64;
    let mut max_ov = 0.0f64;
    for (i, sa) in sqs.iter().enumerate() {
        let gx = (sa.x / cell).floor() as i32;
        let gy = (sa.y / cell).floor() as i32;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(bucket) = grid.get(&(gx + dx, gy + dy)) {
                    for &j in bucket {
                        if j <= i {
                            continue;
                        }
                        let sb = sqs[j];
                        if (sa.x - sb.x).abs() < 1.45 && (sa.y - sb.y).abs() < 1.45 {
                            let ov = sat_overlap_exact(*sa, sb, 1.0);
                            if ov > 0.0 {
                                sum_ov2 += ov * ov;
                                if ov > max_ov {
                                    max_ov = ov;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let energy = sum_ov2 + 4.0 * wall_ov2;
    (sum_ov2, max_ov, max_wall, energy)
}

/// Adjust candidate square count to exactly `target_n`:
/// - If > target_n: greedily drop square with highest (sq_ov2 + 1e-4 * (x + y))
/// - If < target_n: greedily insert at lowest-overlap grid point trying {0, +-theta1, +-theta2}
fn adjust_count(
    mut sqs: Vec<Square>,
    target_n: usize,
    l_box: f64,
    theta1: f64,
    theta2: f64,
) -> Vec<Square> {
    if sqs.len() > target_n {
        let drop_cnt = sqs.len() - target_n;
        let mut alive = vec![true; sqs.len()];
        let mut ov_sum = vec![0.0f64; sqs.len()];
        let cell = 1.5f64;
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(sqs.len());
        for (i, s) in sqs.iter().enumerate() {
            grid.entry(((s.x / cell).floor() as i32, (s.y / cell).floor() as i32))
                .or_default()
                .push(i);
        }
        for (i, sa) in sqs.iter().enumerate() {
            let gx = (sa.x / cell).floor() as i32;
            let gy = (sa.y / cell).floor() as i32;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(bucket) = grid.get(&(gx + dx, gy + dy)) {
                        for &j in bucket {
                            if j <= i {
                                continue;
                            }
                            let ov = sat_overlap_exact(*sa, sqs[j], 1.0);
                            if ov > 0.0 {
                                let o2 = ov * ov;
                                ov_sum[i] += o2;
                                ov_sum[j] += o2;
                            }
                        }
                    }
                }
            }
        }
        for _ in 0..drop_cnt {
            let mut best_i = 0usize;
            let mut best_key = f64::NEG_INFINITY;
            for i in 0..sqs.len() {
                if !alive[i] {
                    continue;
                }
                let key = ov_sum[i] + 1e-4 * (sqs[i].x + sqs[i].y);
                if key > best_key {
                    best_key = key;
                    best_i = i;
                }
            }
            alive[best_i] = false;
            let sa = sqs[best_i];
            let gx = (sa.x / cell).floor() as i32;
            let gy = (sa.y / cell).floor() as i32;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    if let Some(bucket) = grid.get(&(gx + dx, gy + dy)) {
                        for &j in bucket {
                            if !alive[j] {
                                continue;
                            }
                            let ov = sat_overlap_exact(sa, sqs[j], 1.0);
                            if ov > 0.0 {
                                ov_sum[j] = (ov_sum[j] - ov * ov).max(0.0);
                            }
                        }
                    }
                }
            }
        }
        sqs = sqs
            .into_iter()
            .enumerate()
            .filter_map(|(i, s)| if alive[i] { Some(s) } else { None })
            .collect();
    } else if sqs.len() < target_n {
        let mut angles = vec![0.0];
        for &a in &[theta1, -theta1, theta2, -theta2] {
            if a.abs() > 0.04 {
                angles.push(a);
            }
        }
        let need = target_n - sqs.len();
        let step = if l_box > 26.0 { 0.65 } else { 0.50 };
        let nx = ((l_box - 1.0) / step).ceil().max(1.0) as usize;
        let cell = 1.5f64;
        let mut grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(target_n);
        for (i, s) in sqs.iter().enumerate() {
            grid.entry(((s.x / cell).floor() as i32, (s.y / cell).floor() as i32))
                .or_default()
                .push(i);
        }
        for _ in 0..need {
            let mut best_sq = Square {
                x: 0.5 * l_box,
                y: 0.5 * l_box,
                angle: 0.0,
            };
            let mut best_pen = f64::INFINITY;
            for iy in 0..=nx {
                let y = 0.5 + (iy as f64) * step;
                if y > l_box - 0.45 {
                    continue;
                }
                for ix in 0..=nx {
                    let x = 0.5 + (ix as f64) * step;
                    if x > l_box - 0.45 {
                        continue;
                    }
                    let gx = (x / cell).floor() as i32;
                    let gy = (y / cell).floor() as i32;
                    // Quick neighbor gather once per grid point
                    let mut nbrs: Vec<Square> = Vec::with_capacity(12);
                    for dx in -1..=1 {
                        for dy in -1..=1 {
                            if let Some(bucket) = grid.get(&(gx + dx, gy + dy)) {
                                for &j in bucket {
                                    let sb = sqs[j];
                                    if (x - sb.x).abs() < 1.45 && (y - sb.y).abs() < 1.45 {
                                        nbrs.push(sb);
                                    }
                                }
                            }
                        }
                    }
                    for &ang in &angles {
                        let r = sq_half_ext(ang);
                        if x < r - 0.02 || x > l_box - r + 0.02 || y < r - 0.02 || y > l_box - r + 0.02 {
                            continue;
                        }
                        let cand = Square { x, y, angle: ang };
                        let mut pen = 0.0f64;
                        for &nb in &nbrs {
                            let ov = sat_overlap_exact(cand, nb, 1.0);
                            if ov > 0.0 {
                                pen += ov * ov;
                                if pen >= best_pen {
                                    break;
                                }
                            }
                        }
                        if pen < best_pen {
                            best_pen = pen;
                            best_sq = cand;
                            if pen == 0.0 {
                                break;
                            }
                        }
                    }
                    if best_pen == 0.0 {
                        break;
                    }
                }
                if best_pen == 0.0 {
                    break;
                }
            }
            let new_idx = sqs.len();
            grid.entry(((best_sq.x / cell).floor() as i32, (best_sq.y / cell).floor() as i32))
                .or_default()
                .push(new_idx);
            sqs.push(best_sq);
        }
    }
    sqs
}

fn finalize_seed(
    family: &'static str,
    dedup_key: String,
    tag: String,
    theta1: f64,
    theta2: f64,
    mut sqs: Vec<Square>,
    n: usize,
    l_target: f64,
) -> Option<SeedEntry> {
    if sqs.is_empty() || sqs.len() + 28 < n {
        return None;
    }
    scale_centers_to_box(&mut sqs, l_target);
    let mut sqs = adjust_count(sqs, n, l_target, theta1, theta2);
    if sqs.len() != n {
        return None;
    }
    for s in &mut sqs {
        if !s.x.is_finite() || !s.y.is_finite() || !s.angle.is_finite() {
            return None;
        }
        s.angle = normalize_angle(s.angle);
    }
    let (sum_ov2, max_ov, wall_ov, energy) = eval_energy(&sqs, l_target);
    Some(SeedEntry {
        family,
        dedup_key,
        tag,
        theta1: theta1.abs(),
        theta2: theta2.abs(),
        squares: sqs,
        sum_ov2,
        max_ov,
        wall_ov,
        energy,
    })
}

/// Family 1 & 2: Two-band L-corner sheared synthesis (`2b_same` and `2b_opp`).
fn gen_2band_l_seeds(n: usize, l_target: f64, out: &mut Vec<SeedEntry>) {
    let k_tgt = l_target.floor() as usize;
    let w_lo = 4usize;
    let w_hi = 14usize.min(k_tgt.saturating_sub(4));
    if w_hi < w_lo {
        return;
    }

    for &dl in &[0.055f64, 0.095] {
        let l_eff = l_target + dl;
        let k = l_eff.floor() as usize;
        let f = l_eff - k as f64;
        for w1 in w_lo..=w_hi.min(k.saturating_sub(4)) {
            let w1_len = w1 as f64 + f;
            let Some(th1) = solve_theta(w1 + 1, w1_len) else {
                continue;
            };
            for w2 in w_lo..=w1 {
                if w1 + w2 >= k.saturating_sub(2) {
                    continue;
                }
                let w2_len = w2 as f64 + f;
                let Some(th2) = solve_theta(w2 + 1, w2_len) else {
                    continue;
                };
                // Core [W1, L] x [W2, L]
                let mut core = Vec::with_capacity((k - w1) * (k - w2));
                for ix in 0..(k - w1) {
                    for iy in 0..(k - w2) {
                        core.push(Square {
                            x: w1_len + 0.5 + ix as f64,
                            y: w2_len + 0.5 + iy as f64,
                            angle: 0.0,
                        });
                    }
                }
                // Try both wall-flush (true) and core-flush (false) corner uprights
                for &wall_flush in &[true, false] {
                    let mut u = Vec::new();
                    for ix in 0..w1 {
                        for iy in 0..w2 {
                            u.push(Square {
                                x: if wall_flush { 0.5 + ix as f64 } else { w1_len - 0.5 - ix as f64 },
                                y: if wall_flush { 0.5 + iy as f64 } else { w2_len - 0.5 - iy as f64 },
                                angle: 0.0,
                            });
                        }
                    }
                    for iy in 0..(k - w2).min(12) {
                        let y = l_eff - 0.5 - iy as f64;
                        if y - 0.5 < w2_len {
                            continue;
                        }
                        for ix in 0..w1 {
                            u.push(Square {
                                x: if wall_flush { 0.5 + ix as f64 } else { w1_len - 0.5 - ix as f64 },
                                y,
                                angle: 0.0,
                            });
                        }
                    }
                    for ix in 0..(k - w1).min(12) {
                        let x = l_eff - 0.5 - ix as f64;
                        if x - 0.5 < w1_len {
                            continue;
                        }
                        for iy in 0..w2 {
                            u.push(Square {
                                x,
                                y: if wall_flush { 0.5 + iy as f64 } else { w2_len - 0.5 - iy as f64 },
                                angle: 0.0,
                            });
                        }
                    }

                    for &(s1, s2, fam) in &[
                        (1.0, 1.0, "2b_same"),
                        (-1.0, -1.0, "2b_same"),
                        (1.0, -1.0, "2b_opp"),
                        (-1.0, 1.0, "2b_opp"),
                    ] {
                        let b1 = gen_v_band(0.0, w1_len, 0.0, l_eff, w1 + 1, th1, s1, 0.25);
                        let b2 = gen_h_band(0.0, w2_len, 0.0, l_eff, w2 + 1, th2, s2, 0.25);
                        let adj12 = build_adj(&b1, &b2, 1.0);
                        let (k1, k2) = bipartite_mis(b1.len(), b2.len(), &adj12);
                        let mut t = Vec::with_capacity(k1.len() + k2.len());
                        for i in k1 {
                            t.push(b1[i]);
                        }
                        for j in k2 {
                            t.push(b2[j]);
                        }
                        let adj_tu = build_adj(&t, &u, 1.0);
                        let (kt, ku) = bipartite_mis(t.len(), u.len(), &adj_tu);
                        let raw_cnt = core.len() + kt.len() + ku.len();
                        if raw_cnt + 14 < n {
                            continue;
                        }
                        let mut sqs = Vec::with_capacity(raw_cnt);
                        sqs.extend_from_slice(&core);
                        for i in kt {
                            sqs.push(t[i]);
                        }
                        for j in ku {
                            sqs.push(u[j]);
                        }
                        let wf = if wall_flush { "wf" } else { "cf" };
                        let s1c = if s1 > 0.0 { 'p' } else { 'm' };
                        let s2c = if s2 > 0.0 { 'p' } else { 'm' };
                        let tag = format!("{}_w{}_{}_{}{}_{}_d{}", fam, w1, w2, s1c, s2c, wf, (dl * 100.0).round() as i32);
                        let dkey = format!("{}_{}_{}_{}{}", fam, w1, w2, s1c, s2c);
                        if let Some(entry) = finalize_seed(fam, dkey, tag, th1, th2, sqs, n, l_target) {
                            out.push(entry);
                        }
                    }
                }
            }
        }
    }
}

/// Family 3: Opposite-corner 2-band sheared synthesis (`2b_cor`).
/// Band 1 horizontal in top-left [0, L - w2_len] x [L - w1_len, L],
/// Band 2 vertical in bottom-right [L - w2_len, L] x [0, L - w1_len],
/// upright core in BL [0, L - w2_len] x [0, L - w1_len] + TR corner [L - w2_len, L] x [L - w1_len, L].
fn gen_2band_cor_seeds(n: usize, l_target: f64, out: &mut Vec<SeedEntry>) {
    let k_tgt = l_target.floor() as usize;
    let w_lo = 5usize;
    let w_hi = 12usize.min(k_tgt.saturating_sub(6));
    if w_hi < w_lo {
        return;
    }

    for &dl in &[0.055f64, 0.095] {
        let l_eff = l_target + dl;
        let k = l_eff.floor() as usize;
        let f = l_eff - k as f64;
        for w1 in w_lo..=w_hi.min(k.saturating_sub(5)) {
            let w1_len = w1 as f64 + f;
            let Some(th1) = solve_theta(w1 + 1, w1_len) else {
                continue;
            };
            for w2 in w_lo..=w1 {
                if w1 + w2 >= k.saturating_sub(2) {
                    continue;
                }
                let w2_len = w2 as f64 + f;
                let Some(th2) = solve_theta(w2 + 1, w2_len) else {
                    continue;
                };
                // BL upright core [0, L - w2_len] x [0, L - w1_len] has exact width (k - w2) and height (k - w1)!
                let mut core = Vec::with_capacity((k - w2) * (k - w1) + w1 * w2);
                for ix in 0..(k - w2) {
                    for iy in 0..(k - w1) {
                        core.push(Square {
                            x: 0.5 + ix as f64,
                            y: 0.5 + iy as f64,
                            angle: 0.0,
                        });
                    }
                }
                // TR corner [L - w2_len, L] x [L - w1_len, L]
                let mut u_caps = Vec::new();
                for ix in 0..w2 {
                    for iy in 0..w1 {
                        u_caps.push(Square {
                            x: l_eff - 0.5 - ix as f64,
                            y: l_eff - 0.5 - iy as f64,
                            angle: 0.0,
                        });
                    }
                }
                // End-cap uprights inside Band 1 [0, L - w2_len] x [L - w1_len, L]
                let x_split = l_eff - w2_len;
                let y_split = l_eff - w1_len;
                for ix in 0..(k - w2).min(10) {
                    for iy in 0..w1 {
                        u_caps.push(Square {
                            x: 0.5 + ix as f64,
                            y: l_eff - 0.5 - iy as f64,
                            angle: 0.0,
                        });
                    }
                }
                for ix in 0..(k - w2).min(8) {
                    let x = x_split - 0.5 - ix as f64;
                    if x > 10.5 {
                        for iy in 0..w1 {
                            u_caps.push(Square {
                                x,
                                y: l_eff - 0.5 - iy as f64,
                                angle: 0.0,
                            });
                        }
                    }
                }
                // End-cap uprights inside Band 2 [L - w2_len, L] x [0, L - w1_len]
                for iy in 0..(k - w1).min(10) {
                    for ix in 0..w2 {
                        u_caps.push(Square {
                            x: l_eff - 0.5 - ix as f64,
                            y: 0.5 + iy as f64,
                            angle: 0.0,
                        });
                    }
                }
                for iy in 0..(k - w1).min(8) {
                    let y = y_split - 0.5 - iy as f64;
                    if y > 10.5 {
                        for ix in 0..w2 {
                            u_caps.push(Square {
                                x: l_eff - 0.5 - ix as f64,
                                y,
                                angle: 0.0,
                            });
                        }
                    }
                }

                for &(s1, s2) in &[(1.0, -1.0), (1.0, 1.0)] {
                    // B1 horizontal in [0, x_split] x [y_split, l_eff]
                    let b1 = gen_h_band(y_split, w1_len, 0.0, l_eff, w1 + 1, th1, s1, 0.25);
                    // B2 vertical in [x_split, l_eff] x [0, y_split]
                    let b2 = gen_v_band(x_split, w2_len, 0.0, l_eff, w2 + 1, th2, s2, 0.25);
                    let adj12 = build_adj(&b1, &b2, 1.0);
                    let (k1, k2) = bipartite_mis(b1.len(), b2.len(), &adj12);
                    let mut t = Vec::with_capacity(k1.len() + k2.len());
                    for i in k1 {
                        t.push(b1[i]);
                    }
                    for j in k2 {
                        t.push(b2[j]);
                    }
                    let adj_tu = build_adj(&t, &u_caps, 1.0);
                    let (kt, ku) = bipartite_mis(t.len(), u_caps.len(), &adj_tu);
                    let raw_cnt = core.len() + kt.len() + ku.len();
                    if raw_cnt + 14 < n {
                        continue;
                    }
                    let mut sqs = Vec::with_capacity(raw_cnt);
                    sqs.extend_from_slice(&core);
                    for i in kt {
                        sqs.push(t[i]);
                    }
                    for j in ku {
                        sqs.push(u_caps[j]);
                    }
                    let s1c = if s1 > 0.0 { 'p' } else { 'm' };
                    let s2c = if s2 > 0.0 { 'p' } else { 'm' };
                    let tag = format!("2b_cor_w{}_{}_{}{}_d{}", w1, w2, s1c, s2c, (dl * 100.0).round() as i32);
                    let dkey = format!("2b_cor_{}_{}_{}{}", w1, w2, s1c, s2c);
                    if let Some(entry) = finalize_seed("2b_cor", dkey, tag, th1, th2, sqs, n, l_target) {
                        out.push(entry);
                    }
                }
            }
        }
    }
}

/// Family 5b: Direct corner-peel from larger store donors (`peel_donor`).
/// Peels (k_d - k) integer rows/cols from each of the 4 corners of donors with k_d in {k+1, k+2}, |f_d - f| < 0.06.
fn gen_peel_donor_seeds(
    n: usize,
    l_target: f64,
    store: &[Option<(Packing, f64)>],
    out: &mut Vec<SeedEntry>,
) {
    let k_tgt = l_target.floor() as i32;
    let f_tgt = l_target - k_tgt as f64;
    let mut donors: Vec<(f64, usize, f64)> = Vec::new();
    for dn in 15..=1000usize {
        if dn == n {
            continue;
        }
        let Some((ref p, dl)) = store[dn] else {
            continue;
        };
        let dk = dl.floor() as i32;
        let df = dl - dk as f64;
        if dk != k_tgt + 1 && dk != k_tgt + 2 {
            continue;
        }
        if (df - f_tgt).abs() >= 0.06 {
            continue;
        }
        let tilt_cnt = p
            .squares
            .iter()
            .filter(|s| s.angle.to_degrees().abs() > 4.0 && s.angle.to_degrees().abs() < 42.0)
            .count();
        if tilt_cnt < 30 {
            continue;
        }
        let rank = (df - f_tgt).abs() + 0.01 * (dk - k_tgt) as f64;
        donors.push((rank, dn, dl));
    }
    donors.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    donors.truncate(32);

    for &(_, dn, dl) in &donors {
        let Some((ref p, _)) = store[dn] else {
            continue;
        };
        let (min_x, min_y, _, _) = bounding_box(&p.squares);
        let sqs0: Vec<Square> = p
            .squares
            .iter()
            .map(|s| Square {
                x: s.x - min_x,
                y: s.y - min_y,
                angle: normalize_angle(s.angle),
            })
            .collect();
        let dk = dl.floor() as i32;
        let peel = (dk - k_tgt) as f64;
        let (th1, th2) = extract_dominant_angles(&sqs0);
        let mut best_for_donor: Option<SeedEntry> = None;

        for &cx in &[0usize, 1] {
            for &cy in &[0usize, 1] {
                for &ex in &[-0.15f64, 0.0, 0.15] {
                    for &ey in &[-0.15f64, 0.0, 0.15] {
                        let xl = if cx == 1 { peel + ex } else { -0.5 };
                        let xh = if cx == 0 { dl - peel + ex } else { dl + 0.5 };
                        let yl = if cy == 1 { peel + ey } else { -0.5 };
                        let yh = if cy == 0 { dl - peel + ey } else { dl + 0.5 };
                        let kept: Vec<Square> = sqs0
                            .iter()
                            .copied()
                            .filter(|s| s.x >= xl && s.x <= xh && s.y >= yl && s.y <= yh)
                            .collect();
                        if (kept.len() as i32 - n as i32).abs() > 8 {
                            continue;
                        }
                        let tag = format!("pl_{}_c{}{}_e{}_{}", dn, cx, cy, (ex * 100.0).round() as i32, (ey * 100.0).round() as i32);
                        let dkey = format!("peel_donor_{}", dn);
                        if let Some(entry) = finalize_seed("peel_donor", dkey, tag, th1, th2, kept, n, l_target) {
                            let replace = best_for_donor
                                .as_ref()
                                .map(|b| entry.energy < b.energy)
                                .unwrap_or(true);
                            if replace {
                                best_for_donor = Some(entry);
                            }
                        }
                    }
                }
            }
        }
        if let Some(entry) = best_for_donor {
            out.push(entry);
        }
    }
}

/// Family 4: Single-band wall-flush sheared synthesis (`1b_sh`).
fn gen_1band_seeds(n: usize, l_target: f64, out: &mut Vec<SeedEntry>) {
    let k_tgt = l_target.floor() as usize;
    let w_lo = 4usize;
    let w_hi = k_tgt.saturating_sub(2);
    if w_hi < w_lo {
        return;
    }

    for &dl in &[0.05f64, 0.09, 0.14] {
        let l_eff = l_target + dl;
        let k = l_eff.floor() as usize;
        let f = l_eff - k as f64;
        let h_half = k / 2;
        for w in w_lo..=w_hi.min(k.saturating_sub(2)) {
            let w_len = w as f64 + f;
            for d in 1usize..=2 {
                let Some(th) = solve_theta(w + d, w_len) else {
                    continue;
                };
                // Outer upright block [w_len, l_eff] x [0, l_eff]
                let mut outer = Vec::with_capacity((k - w) * k);
                for ix in 0..(k - w) {
                    for iy in 0..k {
                        outer.push(Square {
                            x: w_len + 0.5 + ix as f64,
                            y: 0.5 + iy as f64,
                            angle: 0.0,
                        });
                    }
                }
                // Dual-end upright triangles inside [0, w_len] x [0, l_eff]
                let mut best_cnt = 0usize;
                let mut best_sqs: Option<Vec<Square>> = None;
                for &(lb, lt) in &[(true, true), (true, false), (false, true)] {
                    let mut u = Vec::with_capacity(w * k);
                    for iy in 0..h_half {
                        for ix in 0..w {
                            let x = if lb { 0.5 + ix as f64 } else { w_len - 0.5 - ix as f64 };
                            u.push(Square {
                                x,
                                y: 0.5 + iy as f64,
                                angle: 0.0,
                            });
                        }
                    }
                    for iy in 0..(k - h_half) {
                        for ix in 0..w {
                            let x = if lt { 0.5 + ix as f64 } else { w_len - 0.5 - ix as f64 };
                            u.push(Square {
                                x,
                                y: l_eff - 0.5 - iy as f64,
                                angle: 0.0,
                            });
                        }
                    }
                    for &ph in &[0.0f64, 0.25, 0.5, 0.75] {
                        let b = gen_v_band(0.0, w_len, 0.0, l_eff, w + d, th, 1.0, ph);
                        let adj = build_adj(&b, &u, 1.0);
                        let (kb, ku) = bipartite_mis(b.len(), u.len(), &adj);
                        let cnt = outer.len() + kb.len() + ku.len();
                        if cnt > best_cnt {
                            best_cnt = cnt;
                            let mut sqs = Vec::with_capacity(cnt);
                            sqs.extend_from_slice(&outer);
                            for i in kb {
                                sqs.push(b[i]);
                            }
                            for j in ku {
                                sqs.push(u[j]);
                            }
                            best_sqs = Some(sqs);
                        }
                    }
                }
                if let Some(sqs) = best_sqs {
                    if sqs.len() + 14 >= n {
                        let tag = format!("1b_sh_w{}_d{}_dl{}", w, d, (dl * 100.0).round() as i32);
                        let dkey = format!("1b_sh_{}_{}", w, d);
                        if let Some(entry) = finalize_seed("1b_sh", dkey, tag, th, 0.0, sqs, n, l_target) {
                            out.push(entry);
                        }
                    }
                }
            }
        }
    }
}

fn transpose_sqs(sqs: &[Square]) -> Vec<Square> {
    sqs.iter()
        .map(|s| Square {
            x: s.y,
            y: s.x,
            angle: -s.angle,
        })
        .collect()
}

fn measure_wh(sqs: &[Square]) -> (f64, f64, f64) {
    let (min_x, min_y, max_x, max_y) = bounding_box(sqs);
    let w = max_x - min_x;
    let h = max_y - min_y;
    (w.max(h), w, h)
}

/// Spatial-aware 1D lane/upright splice along y.
fn splice_axis_y(sqs: &[Square], q: i32, y_win: (f64, f64)) -> Vec<(String, Vec<Square>)> {
    if q == 0 {
        return vec![("0".to_string(), sqs.to_vec())];
    }
    let (_, _, h) = measure_wh(sqs);
    let mut out = Vec::new();

    // Option A: pure horizontal upright fault cut (minimal tilted crossings)
    let mut best_yc: Option<f64> = None;
    let mut best_cross = usize::MAX;
    let h_int = h.floor() as i32;
    for ky in 1..h_int {
        for &yc in &[ky as f64, h - ky as f64] {
            if yc < 1.5 || yc > h - 1.5 {
                continue;
            }
            let cross = sqs
                .iter()
                .filter(|s| s.angle.to_degrees().abs() > 2.0 && (s.y - yc).abs() < 0.7)
                .count();
            if cross < best_cross {
                best_cross = cross;
                best_yc = Some(yc);
            }
        }
    }
    if let Some(yc) = best_yc {
        if best_cross <= 1 {
            let mut ns = Vec::with_capacity(sqs.len() + 40);
            if q < 0 {
                let del_k = (-q) as f64;
                for s in sqs {
                    if s.y < yc {
                        ns.push(*s);
                    } else if s.y >= yc + del_k {
                        ns.push(Square {
                            x: s.x,
                            y: s.y - del_k,
                            angle: s.angle,
                        });
                    }
                }
            } else {
                let dup: Vec<Square> = sqs
                    .iter()
                    .copied()
                    .filter(|s| s.y >= yc - 1.0 && s.y < yc)
                    .collect();
                for s in sqs {
                    if s.y < yc {
                        ns.push(*s);
                    } else {
                        ns.push(Square {
                            x: s.x,
                            y: s.y + q as f64,
                            angle: s.angle,
                        });
                    }
                }
                for t in 1..=q {
                    for s in &dup {
                        ns.push(Square {
                            x: s.x,
                            y: s.y + t as f64,
                            angle: s.angle,
                        });
                    }
                }
            }
            out.push(("up".to_string(), ns));
        }
    }

    // Option B: spatial-windowed tilted band lane splice
    let (ylo, yhi) = y_win;
    let tilted_in: Vec<Square> = sqs
        .iter()
        .copied()
        .filter(|s| s.angle.to_degrees().abs() > 5.0 && s.y >= ylo && s.y <= yhi)
        .collect();
    if tilted_in.len() >= 18 {
        for &sgn in &[1.0f64, -1.0] {
            let sub: Vec<Square> = tilted_in
                .iter()
                .copied()
                .filter(|s| (s.angle > 0.0) == (sgn > 0.0))
                .collect();
            if sub.len() < 18 {
                continue;
            }
            let mean_a = sub.iter().map(|s| s.angle).sum::<f64>() / sub.len() as f64;
            let (sa, ca) = mean_a.sin_cos();
            let ymid = 0.5 * (ylo + yhi);
            let mid_sub: Vec<Square> = sub
                .iter()
                .copied()
                .filter(|s| (s.y - ymid).abs() < 3.5)
                .collect();
            if mid_sub.len() < 5 {
                continue;
            }
            let xm_lo = mid_sub.iter().map(|s| s.x).fold(f64::INFINITY, f64::min) - 1.5;
            let xm_hi = mid_sub.iter().map(|s| s.x).fold(f64::NEG_INFINITY, f64::max) + 1.5;

            let mut band = Vec::new();
            let mut other = Vec::new();
            for &s in sqs {
                if (s.angle - mean_a).to_degrees().abs() < 8.5
                    && s.x >= xm_lo
                    && s.x <= xm_hi
                    && s.y >= ylo - 4.0
                    && s.y <= yhi + 4.0
                {
                    band.push(s);
                } else {
                    other.push(s);
                }
            }
            if band.len() < 18 {
                continue;
            }
            let mut items: Vec<(f64, f64, Square)> = band
                .into_iter()
                .map(|s| (-s.x * sa + s.y * ca, s.x * ca + s.y * sa, s))
                .collect();
            items.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

            let mut lanes: Vec<Vec<(f64, f64, Square)>> = Vec::new();
            for it in items {
                if let Some(last) = lanes.last_mut() {
                    if it.0 - last.last().unwrap().0 <= 0.45 {
                        last.push(it);
                        continue;
                    }
                }
                lanes.push(vec![it]);
            }
            let max_len = lanes.iter().map(|l| l.len()).max().unwrap_or(0);
            let full_idxs: Vec<usize> = lanes
                .iter()
                .enumerate()
                .filter_map(|(i, l)| if l.len() + 1 >= max_len { Some(i) } else { None })
                .collect();
            if full_idxs.len() < q.unsigned_abs() as usize + 3 {
                continue;
            }
            let mid_i = full_idxs[full_idxs.len() / 2];
            if mid_i + 1 >= lanes.len() {
                continue;
            }
            let y0_mean = lanes[mid_i].iter().map(|t| t.2.y).sum::<f64>() / lanes[mid_i].len() as f64;
            let y1_mean = lanes[mid_i + 1].iter().map(|t| t.2.y).sum::<f64>() / lanes[mid_i + 1].len() as f64;
            let dy_lane = y1_mean - y0_mean;
            if !(0.95..=1.35).contains(&dy_lane) {
                continue;
            }
            let y_cut = y0_mean.round();
            let dy_shift = q as f64;
            let mut ns = Vec::with_capacity(sqs.len() + 40);
            if q < 0 {
                let del_k = (-q) as usize;
                for (idx, l) in lanes.iter().enumerate() {
                    if idx < mid_i {
                        for t in l {
                            ns.push(t.2);
                        }
                    } else if idx >= mid_i + del_k {
                        for t in l {
                            ns.push(Square {
                                x: t.2.x,
                                y: t.2.y + dy_shift,
                                angle: t.2.angle,
                            });
                        }
                    }
                }
                for s in &other {
                    if s.y < y_cut {
                        ns.push(*s);
                    } else if s.y >= y_cut + del_k as f64 {
                        ns.push(Square {
                            x: s.x,
                            y: s.y + dy_shift,
                            angle: s.angle,
                        });
                    }
                }
            } else {
                for (idx, l) in lanes.iter().enumerate() {
                    if idx <= mid_i {
                        for t in l {
                            ns.push(t.2);
                        }
                    } else {
                        for t in l {
                            ns.push(Square {
                                x: t.2.x,
                                y: t.2.y + dy_shift,
                                angle: t.2.angle,
                            });
                        }
                    }
                }
                for t in 1..=q {
                    let frac = (t as f64) * (dy_shift / q as f64);
                    for it in &lanes[mid_i] {
                        ns.push(Square {
                            x: it.2.x,
                            y: it.2.y + frac,
                            angle: it.2.angle,
                        });
                    }
                }
                let dup: Vec<Square> = other
                    .iter()
                    .copied()
                    .filter(|s| s.y >= y_cut - 1.0 && s.y < y_cut && s.angle.to_degrees().abs() < 2.0)
                    .collect();
                for s in &other {
                    if s.y < y_cut {
                        ns.push(*s);
                    } else {
                        ns.push(Square {
                            x: s.x,
                            y: s.y + dy_shift,
                            angle: s.angle,
                        });
                    }
                }
                for t in 1..=q {
                    let frac = (t as f64) * (dy_shift / q as f64);
                    for s in &dup {
                        ns.push(Square {
                            x: s.x,
                            y: s.y + frac,
                            angle: s.angle,
                        });
                    }
                }
            }
            let sgn_ch = if sgn > 0.0 { 'p' } else { 'm' };
            out.push((format!("b{}", sgn_ch), ns));
        }
    }
    out
}

/// Extract top 2 distinct non-upright angle modes (radians, abs).
fn extract_dominant_angles(sqs: &[Square]) -> (f64, f64) {
    let mut bins: BTreeMap<i32, (f64, usize)> = BTreeMap::new();
    for s in sqs {
        let deg = s.angle.to_degrees();
        if deg.abs() < 3.0 || deg.abs() > 42.0 {
            continue;
        }
        let b = (deg.abs() / 3.0).round() as i32;
        let e = bins.entry(b).or_insert((0.0, 0));
        e.0 += deg.abs().to_radians();
        e.1 += 1;
    }
    let mut ranked: Vec<(usize, f64)> = bins
        .into_values()
        .map(|(sum_a, cnt)| (cnt, sum_a / cnt as f64))
        .collect();
    ranked.sort_by(|a, b| b.0.cmp(&a.0));
    let th1 = ranked.first().map(|t| t.1).unwrap_or(0.35);
    let th2 = ranked
        .iter()
        .skip(1)
        .find(|t| (t.1 - th1).abs() > 0.05)
        .map(|t| t.1)
        .unwrap_or(th1);
    (th1, th2)
}

/// Family 5: 2-Axis Dual-Band Surgery from store donors (`dual_donor`).
fn gen_dual_donor_seeds(
    n: usize,
    l_target: f64,
    store: &[Option<(Packing, f64)>],
    out: &mut Vec<SeedEntry>,
) {
    let k_tgt = l_target.floor() as i32;
    let f_tgt = l_target - k_tgt as f64;

    // Collect top candidate donors ranked by |f_d - f_tgt| then |k_d - k_tgt|.
    let mut donors: Vec<(f64, usize, f64)> = Vec::new();
    for dn in 15..=1000usize {
        if dn == n {
            continue;
        }
        let Some((ref p, dl)) = store[dn] else {
            continue;
        };
        let dk = dl.floor() as i32;
        let df = dl - dk as f64;
        if (dk - k_tgt).abs() < 1 || (dk - k_tgt).abs() > 4 {
            continue;
        }
        if (df - f_tgt).abs() >= 0.06 {
            continue;
        }
        let tilt_cnt = p
            .squares
            .iter()
            .filter(|s| s.angle.to_degrees().abs() > 4.0 && s.angle.to_degrees().abs() < 42.0)
            .count();
        if tilt_cnt < 40 {
            continue;
        }
        let rank = (df - f_tgt).abs() + 0.008 * (dk - k_tgt).abs() as f64;
        donors.push((rank, dn, dl));
    }
    donors.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    donors.truncate(28);

    for &(_, dn, dl) in &donors {
        let Some((ref p, _)) = store[dn] else {
            continue;
        };
        let (min_x, min_y, _, _) = bounding_box(&p.squares);
        let sqs0: Vec<Square> = p
            .squares
            .iter()
            .map(|s| Square {
                x: s.x - min_x,
                y: s.y - min_y,
                angle: normalize_angle(s.angle),
            })
            .collect();
        let dk = dl.floor() as i32;
        let q_base = k_tgt - dk;
        let (th1, th2) = extract_dominant_angles(&sqs0);
        // Try multiple spatial windows to cleanly catch L-bands and opposite-corner bands
        let y_wins = [(0.15 * dl, 0.85 * dl), (0.35 * dl, 0.90 * dl), (0.10 * dl, 0.65 * dl)];
        let mut best_for_donor: Option<SeedEntry> = None;

        for &qy in &[q_base - 1, q_base, q_base + 1] {
            if qy.abs() > 3 {
                continue;
            }
            for &qx in &[q_base - 1, q_base, q_base + 1] {
                if qx.abs() > 3 || (qx - qy).abs() > 1 || (qx == 0 && qy == 0) {
                    continue;
                }
                for &yw in &y_wins {
                    let y_res = splice_axis_y(&sqs0, qy, yw);
                    for (ym, sq_y) in y_res {
                        let x_res = if qx == 0 {
                            vec![("0".to_string(), sq_y)]
                        } else {
                            let sq_t = transpose_sqs(&sq_y);
                            splice_axis_y(&sq_t, qx, yw)
                                .into_iter()
                                .map(|(xm, s)| (xm, transpose_sqs(&s)))
                                .collect()
                        };
                        for (xm, sq_xy) in x_res {
                            let diff = sq_xy.len() as i32 - n as i32;
                            if diff.abs() > 12 {
                                continue;
                            }
                            let (ln, wn, hn) = measure_wh(&sq_xy);
                            if (wn - hn).abs() > 0.35 || ln > l_target + 0.35 {
                                continue;
                            }
                            let tag = format!("dd_{}_q{}_{}_{}_{}", dn, qx, qy, xm, ym);
                            let dkey = format!("dual_donor_{}", dn);
                            if let Some(entry) =
                                finalize_seed("dual_donor", dkey, tag, th1, th2, sq_xy, n, l_target)
                            {
                                let replace = best_for_donor
                                    .as_ref()
                                    .map(|b| entry.energy < b.energy)
                                    .unwrap_or(true);
                                if replace {
                                    best_for_donor = Some(entry);
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(entry) = best_for_donor {
            out.push(entry);
        }
    }
}

/// Family 6: Current packing scaled to L_target + melted-boundary perturbations (`cur_melt`).
fn gen_cur_melt_seeds(
    n: usize,
    cur_p: &Packing,
    l_target: f64,
    out: &mut Vec<SeedEntry>,
) {
    let mut base = cur_p.squares.clone();
    scale_centers_to_box(&mut base, l_target);
    let (th1, th2) = extract_dominant_angles(&base);
    if let Some(entry) = finalize_seed(
        "cur_melt",
        "cur_exact".to_string(),
        "cur_scaled".to_string(),
        th1,
        th2,
        base.clone(),
        n,
        l_target,
    ) {
        out.push(entry);
    }

    let mut rng = Rng::new(0xC8_1337_u64 ^ (n as u64).wrapping_mul(0x9E3779B97F4A7C15));
    for pi in 0..5usize {
        let mut sqs = base.clone();
        let pos_amp = 0.08 + 0.02 * (pi as f64);
        let ang_amp = 0.06 + 0.015 * (pi as f64);
        for s in &mut sqs {
            let r = sq_half_ext(s.angle);
            let near_wall =
                s.x - r < 1.5 || s.x + r > l_target - 1.5 || s.y - r < 1.5 || s.y + r > l_target - 1.5;
            let tilted = s.angle.to_degrees().abs() > 2.0;
            if tilted || near_wall {
                s.x += rng.uniform(-pos_amp, pos_amp);
                s.y += rng.uniform(-pos_amp, pos_amp);
                s.angle = normalize_angle(s.angle + rng.uniform(-ang_amp, ang_amp));
            }
        }
        let tag = format!("cur_melt_{}", pi);
        let dkey = format!("cur_melt_{}", pi);
        if let Some(entry) = finalize_seed("cur_melt", dkey, tag, th1, th2, sqs, n, l_target) {
            out.push(entry);
        }
    }
}

/// Deduplicate & select `num_seeds` diverse seeds round-robin across all 6 families.
fn select_diverse_seeds(candidates: Vec<SeedEntry>, num_seeds: usize) -> Vec<SeedEntry> {
    let mut best_by_key: HashMap<String, SeedEntry> = HashMap::new();
    for c in candidates {
        let replace = best_by_key
            .get(&c.dedup_key)
            .map(|old| c.energy < old.energy)
            .unwrap_or(true);
        if replace {
            best_by_key.insert(c.dedup_key.clone(), c);
        }
    }

    let family_order = [
        "cur_melt",
        "peel_donor",
        "dual_donor",
        "2b_same",
        "2b_opp",
        "2b_cor",
        "1b_sh",
    ];
    let mut buckets: HashMap<&'static str, Vec<SeedEntry>> = HashMap::new();
    for c in best_by_key.into_values() {
        buckets.entry(c.family).or_default().push(c);
    }
    for v in buckets.values_mut() {
        v.sort_by(|a, b| {
            let sa = a.sum_ov2 + 0.5 * a.max_ov * a.max_ov + 2.0 * a.wall_ov * a.wall_ov;
            let sb = b.sum_ov2 + 0.5 * b.max_ov * b.max_ov + 2.0 * b.wall_ov * b.wall_ov;
            sa.partial_cmp(&sb).unwrap()
        });
    }

    // Reserve at most 2 cur_melt slots so 30/32 seeds are genuinely new topologies!
    let mut selected = Vec::with_capacity(num_seeds);
    let mut cursors: HashMap<&'static str, usize> = HashMap::new();
    let max_cur = 2usize;
    loop {
        if selected.len() >= num_seeds {
            break;
        }
        let mut added_any = false;
        for &fam in &family_order {
            if selected.len() >= num_seeds {
                break;
            }
            let cur_idx = *cursors.get(fam).unwrap_or(&0);
            if fam == "cur_melt" && cur_idx >= max_cur {
                continue;
            }
            if let Some(list) = buckets.get(fam) {
                if cur_idx < list.len() {
                    selected.push(list[cur_idx].clone());
                    cursors.insert(fam, cur_idx + 1);
                    added_any = true;
                }
            }
        }
        if !added_any {
            break;
        }
    }
    selected
}

pub fn generate_seeds_for_n(
    store_dir: &Path,
    n: usize,
    l_target: f64,
    num_seeds: usize,
) -> Result<Vec<SeedEntry>, String> {
    let store = load_all_store(store_dir);
    let (cur_p, _) = store[n]
        .as_ref()
        .ok_or_else(|| format!("puzzle n={} missing from store {}", n, store_dir.display()))?;

    let mut all = Vec::new();
    gen_cur_melt_seeds(n, cur_p, l_target, &mut all);
    gen_peel_donor_seeds(n, l_target, &store, &mut all);
    gen_dual_donor_seeds(n, l_target, &store, &mut all);
    gen_2band_l_seeds(n, l_target, &mut all);
    gen_2band_cor_seeds(n, l_target, &mut all);
    gen_1band_seeds(n, l_target, &mut all);

    let mut selected = select_diverse_seeds(all, num_seeds);
    for s in &mut selected {
        center_in_box(&mut s.squares, l_target);
        // Clamp softly inside bounds after centering
        for sq in &mut s.squares {
            let r = sq_half_ext(sq.angle);
            sq.x = sq.x.clamp(r, (l_target - r).max(r));
            sq.y = sq.y.clamp(r, (l_target - r).max(r));
        }
    }
    Ok(selected)
}

pub fn write_seeds_bin(
    path: &Path,
    n: usize,
    l_target: f64,
    seeds: &[SeedEntry],
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {}: {}", path.display(), e))?;
    let mut w = BufWriter::new(f);
    w.write_all(&SEED_MAGIC.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(n as i32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(seeds.len() as i32).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&l_target.to_le_bytes()).map_err(|e| e.to_string())?;

    for s in seeds {
        w.write_all(&(s.theta1 as f32).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(s.theta2 as f32).to_le_bytes()).map_err(|e| e.to_string())?;
        let mut tag_buf = [0u8; 32];
        let bytes = s.tag.as_bytes();
        let copy_len = bytes.len().min(31);
        tag_buf[..copy_len].copy_from_slice(&bytes[..copy_len]);
        w.write_all(&tag_buf).map_err(|e| e.to_string())?;
        for sq in &s.squares {
            w.write_all(&(sq.x as f32).to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&(sq.y as f32).to_le_bytes()).map_err(|e| e.to_string())?;
            w.write_all(&(sq.angle as f32).to_le_bytes()).map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn run_band_seeds(
    store_dir: &Path,
    n: usize,
    l_target: f64,
    num_seeds: usize,
    out_bin: &Path,
    out_meta: Option<&Path>,
) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let seeds = generate_seeds_for_n(store_dir, n, l_target, num_seeds)?;
    write_seeds_bin(out_bin, n, l_target, &seeds)?;

    let mut fam_cnt: HashMap<&str, usize> = HashMap::new();
    let mut meta_rows = Vec::with_capacity(seeds.len());
    for (idx, s) in seeds.iter().enumerate() {
        *fam_cnt.entry(s.family).or_insert(0) += 1;
        meta_rows.push(SeedMetaRow {
            idx,
            family: s.family.to_string(),
            tag: s.tag.clone(),
            theta1_deg: s.theta1.to_degrees(),
            theta2_deg: s.theta2.to_degrees(),
            sum_ov2: s.sum_ov2,
            max_ov: s.max_ov,
            wall_ov: s.wall_ov,
            energy: s.energy,
        });
    }
    if let Some(mp) = out_meta {
        let json = serde_json::to_string_pretty(&meta_rows).map_err(|e| e.to_string())?;
        fs::write(mp, json).map_err(|e| e.to_string())?;
    }
    let best_ov = seeds
        .iter()
        .map(|s| s.max_ov)
        .fold(f64::INFINITY, f64::min);
    let best_e = seeds
        .iter()
        .map(|s| s.energy)
        .fold(f64::INFINITY, f64::min);
    let mut fams: Vec<(&str, usize)> = fam_cnt.into_iter().collect();
    fams.sort_by_key(|t| t.0);
    let fam_str = fams
        .iter()
        .map(|(k, v)| format!("{}={}", k, v))
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "band-seeds n={} L_tgt={:.6} seeds={} [{}] best_ov={:.5} best_E={:.5} dt={:.2}s",
        n,
        l_target,
        seeds.len(),
        fam_str,
        best_ov,
        best_e,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn test_band_seeds_n229_and_n797() {
        let store_dir = Path::new("../solutions/best");
        if !store_dir.join("n_0229.json").exists() {
            return;
        }
        for &(n, l_tgt) in &[(229usize, 15.648f64), (797usize, 28.726f64)] {
            let seeds = generate_seeds_for_n(store_dir, n, l_tgt, 32).expect("generate seeds");
            assert_eq!(seeds.len(), 32, "expected 32 seeds for n={}", n);
            let fams: HashSet<&str> = seeds.iter().map(|s| s.family).collect();
            assert!(
                fams.len() >= 4,
                "expected >= 4 families for n={}, got {:?}",
                n,
                fams
            );
            for s in &seeds {
                assert_eq!(s.squares.len(), n);
                for sq in &s.squares {
                    assert!(sq.x.is_finite() && sq.y.is_finite() && sq.angle.is_finite());
                }
            }
        }
    }
}
