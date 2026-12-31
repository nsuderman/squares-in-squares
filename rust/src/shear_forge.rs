use crate::band_seeds::bipartite_mis;
use crate::closure::load_all_store;
use crate::dd_sat::center_packing;
use crate::geom::{bounding_box, max_overlap, measure_side, sat_overlap_exact, EnergyParams};
use crate::graft_milp::{milp_upright_refill, HighsMipCtx};
use crate::hopper::find_top_voids;
use crate::lbfgs::Lbfgs;
use crate::model::{append_candidate_jsonl, normalize_angle, Packing, Square};
use crate::slp::{slp_compact_with_ctx, HighsCtx};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone)]
struct TiltedPool {
    family: &'static str,
    deg: f64,
    squares: Vec<Square>,
}

#[derive(Clone)]
struct SeamHit {
    family: &'static str,
    deg: f64,
    u_name: String,
    l_box: f64,
    ov_tol: f64,
    total_raw: usize,
    deficit: i32,
    t_squares: Vec<Square>,
    squares: Vec<Square>,
}

#[derive(Clone)]
struct RelaxCand {
    family: &'static str,
    deg: f64,
    u_name: String,
    l_box: f64,
    ov_tol: f64,
    total_raw: usize,
    deficit: i32,
    squares: Vec<Square>,
}

#[inline]
fn square_r(angle: f64) -> f64 {
    let (sa, ca) = angle.sin_cos();
    0.5 * (ca.abs() + sa.abs())
}

/// Exact wall-flush sheared-lane strip inside `[x_lo, x_hi] x [y_lo, y_hi]` at exact angle `th`.
/// Internal spacing is `side_scale` along `e_par = (cos th, sin th)` and `side_scale` along `e_perp = (-sin th, cos th)`.
fn build_wall_flush_strip(
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
    th: f64,
    shift_u: f64,
    side_scale: f64,
    flush_mode: u8,
) -> Vec<Square> {
    let (s, c) = th.sin_cos();
    let r = 0.5 * side_scale * (c.abs() + s.abs());
    let xl = x_lo + r;
    let xh = x_hi - r;
    let yl = y_lo + r;
    let yh = y_hi - r;
    if xh < xl || yh < yl {
        return Vec::new();
    }

    let corners = [(xl, yl), (xh, yl), (xl, yh), (xh, yh)];
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    for (x, y) in corners {
        let u = -x * s + y * c;
        u_min = u_min.min(u);
        u_max = u_max.max(u);
    }
    let j0 = (u_min / side_scale - shift_u).floor() as i32 - 1;
    let j1 = (u_max / side_scale - shift_u).ceil() as i32 + 1;

    let mut out = Vec::new();
    let ang = normalize_angle(th);
    for j in j0..=j1 {
        let u = (j as f64 + shift_u) * side_scale;
        let mut v_lo = f64::NEG_INFINITY;
        let mut v_hi = f64::INFINITY;

        if c.abs() > 1e-10 {
            let mut a1 = (xl + u * s) / c;
            let mut a2 = (xh + u * s) / c;
            if a1 > a2 {
                std::mem::swap(&mut a1, &mut a2);
            }
            v_lo = v_lo.max(a1);
            v_hi = v_hi.min(a2);
        } else if (-u * s) < xl - 1e-9 || (-u * s) > xh + 1e-9 {
            continue;
        }

        if s.abs() > 1e-10 {
            let mut b1 = (yl - u * c) / s;
            let mut b2 = (yh - u * c) / s;
            if b1 > b2 {
                std::mem::swap(&mut b1, &mut b2);
            }
            v_lo = v_lo.max(b1);
            v_hi = v_hi.min(b2);
        } else if (u * c) < yl - 1e-9 || (u * c) > yh + 1e-9 {
            continue;
        }

        if v_hi < v_lo - 1e-9 {
            continue;
        }
        let span = (v_hi - v_lo).max(0.0);
        let cnt = (span / side_scale + 1e-9).floor() as usize + 1;
        let rem = (span - (cnt - 1) as f64 * side_scale).max(0.0);
        let v_start = match flush_mode {
            0 => v_lo,
            1 => v_lo + rem,
            _ => v_lo + 0.5 * rem,
        };
        for k in 0..cnt {
            let v = v_start + (k as f64) * side_scale;
            let x = -u * s + v * c;
            let y = u * c + v * s;
            if x >= xl - 1e-9 && x <= xh + 1e-9 && y >= yl - 1e-9 && y <= yh + 1e-9 {
                out.push(Square { x, y, angle: ang });
            }
        }
    }
    out
}

/// Full-box rigid rotated lattice `side_scale * R(th) * (Z + shift_u, Z + shift_v)` clipped to `[r, l_box - r]^2`.
fn build_rotated_lattice(
    l_box: f64,
    th: f64,
    shift_u: f64,
    shift_v: f64,
    side_scale: f64,
) -> Vec<Square> {
    let (s, c) = th.sin_cos();
    let r = 0.5 * side_scale * (c.abs() + s.abs());
    let xl = r;
    let xh = l_box - r;
    let yl = r;
    let yh = l_box - r;
    if xh < xl || yh < yl {
        return Vec::new();
    }

    let corners = [(xl, yl), (xh, yl), (xl, yh), (xh, yh)];
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for (x, y) in corners {
        let u = -x * s + y * c;
        let v = x * c + y * s;
        u_min = u_min.min(u);
        u_max = u_max.max(u);
        v_min = v_min.min(v);
        v_max = v_max.max(v);
    }
    let j0 = (u_min / side_scale - shift_u).floor() as i32 - 1;
    let j1 = (u_max / side_scale - shift_u).ceil() as i32 + 1;
    let i0 = (v_min / side_scale - shift_v).floor() as i32 - 1;
    let i1 = (v_max / side_scale - shift_v).ceil() as i32 + 1;

    let mut out = Vec::new();
    let ang = normalize_angle(th);
    for j in j0..=j1 {
        let u = (j as f64 + shift_u) * side_scale;
        for i in i0..=i1 {
            let v = (i as f64 + shift_v) * side_scale;
            let x = -u * s + v * c;
            let y = u * c + v * s;
            if x >= xl - 1e-9 && x <= xh + 1e-9 && y >= yl - 1e-9 && y <= yh + 1e-9 {
                out.push(Square { x, y, angle: ang });
            }
        }
    }
    out
}

/// Exact Hopcroft-Karp bipartite MIS merge between two internally non-overlapping square slices.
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

/// Zero-overlap multi-corner upright grid partitions inside `[0, l_box]^2`.
fn build_upright_partitions(l_box: f64) -> Vec<(String, Vec<Square>)> {
    let k = (l_box + 1e-9).floor() as usize;
    let f = (l_box - k as f64).max(0.0);
    if k == 0 {
        return Vec::new();
    }
    let mut parts: Vec<(String, Vec<Square>)> = Vec::new();
    let cap = k * k;

    // 4 single corner anchors
    for (name, ox, oy) in [
        ("a00", 0.0, 0.0),
        ("af0", f, 0.0),
        ("a0f", 0.0, f),
        ("aff", f, f),
    ] {
        let mut sq = Vec::with_capacity(cap);
        for i in 0..k {
            for j in 0..k {
                sq.push(Square {
                    x: ox + i as f64 + 0.5,
                    y: oy + j as f64 + 0.5,
                    angle: 0.0,
                });
            }
        }
        parts.push((name.to_string(), sq));
    }

    // diag_main(sp) and diag_anti(sp) for sp in [k-3..=k+2]
    let sp_lo = k.saturating_sub(3);
    let sp_hi = k + 2;
    for sp in sp_lo..=sp_hi {
        let mut dm = Vec::with_capacity(cap);
        let mut da = Vec::with_capacity(cap);
        for i in 0..k {
            for j in 0..k {
                if i + j < sp {
                    dm.push(Square {
                        x: i as f64 + 0.5,
                        y: j as f64 + 0.5,
                        angle: 0.0,
                    });
                } else {
                    dm.push(Square {
                        x: i as f64 + f + 0.5,
                        y: j as f64 + f + 0.5,
                        angle: 0.0,
                    });
                }
                if i + (k - 1 - j) < sp {
                    da.push(Square {
                        x: i as f64 + 0.5,
                        y: j as f64 + f + 0.5,
                        angle: 0.0,
                    });
                } else {
                    da.push(Square {
                        x: i as f64 + f + 0.5,
                        y: j as f64 + 0.5,
                        angle: 0.0,
                    });
                }
            }
        }
        parts.push((format!("dm{}", sp), dm));
        parts.push((format!("da{}", sp), da));
    }

    // split_x(sx) for sx in [k/3, k/2, 2*k/3] (both oy=0 and oy=f)
    for sx in [k / 3, k / 2, (2 * k) / 3] {
        for (tag, oy) in [("0", 0.0), ("f", f)] {
            let mut sq = Vec::with_capacity(cap);
            for i in 0..k {
                let ox = if i < sx { 0.0 } else { f };
                for j in 0..k {
                    sq.push(Square {
                        x: i as f64 + ox + 0.5,
                        y: j as f64 + oy + 0.5,
                        angle: 0.0,
                    });
                }
            }
            parts.push((format!("sx{}_{}", sx, tag), sq));
        }
    }

    // split_y(sy) for sy in [k/3, k/2, 2*k/3] (both ox=0 and ox=f)
    for sy in [k / 3, k / 2, (2 * k) / 3] {
        for (tag, ox) in [("0", 0.0), ("f", f)] {
            let mut sq = Vec::with_capacity(cap);
            for i in 0..k {
                for j in 0..k {
                    let oy = if j < sy { 0.0 } else { f };
                    sq.push(Square {
                        x: i as f64 + ox + 0.5,
                        y: j as f64 + oy + 0.5,
                        angle: 0.0,
                    });
                }
            }
            parts.push((format!("sy{}_{}", sy, tag), sq));
        }
    }

    // quad4(sx, sy)
    for (sx, sy) in [
        (k / 2, k / 2),
        (k / 3, k / 3),
        ((2 * k) / 3, (2 * k) / 3),
        (k / 3, (2 * k) / 3),
        ((2 * k) / 3, k / 3),
    ] {
        let mut sq = Vec::with_capacity(cap);
        for i in 0..k {
            let ox = if i < sx { 0.0 } else { f };
            for j in 0..k {
                let oy = if j < sy { 0.0 } else { f };
                sq.push(Square {
                    x: i as f64 + ox + 0.5,
                    y: j as f64 + oy + 0.5,
                    angle: 0.0,
                });
            }
        }
        parts.push((format!("q{}_{}", sx, sy), sq));
    }

    parts
}

/// Generate all 4 full-box tilted pools (with slight 0.994 compression to unlock non-45 deg sawtooth seams).
fn generate_tilted_pools(l_box: f64) -> Vec<TiltedPool> {
    let mut pools: Vec<TiltedPool> = Vec::new();

    // Pool 1: Full-box wall-flush sheared lanes (1.0 deg grid [14..45] + Pythagorean half-angles)
    let mut degs: Vec<f64> = Vec::new();
    let mut d = 14.0f64;
    while d <= 45.01 {
        degs.push(d);
        d += 1.0;
    }
    let pyth: [f64; 9] = [14.25, 16.26, 18.92, 22.62, 26.57, 28.07, 33.69, 36.87, 43.60];
    for p in pyth {
        if !degs.iter().any(|&x| (x - p).abs() < 0.1) {
            degs.push(p);
        }
    }
    degs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    for deg in degs {
        let th = deg.to_radians();
        for &sh in &[0.0f64, 0.25, 0.5, 0.75] {
            for &fm in &[0u8, 2u8] {
                let sq = build_wall_flush_strip(0.0, l_box, 0.0, l_box, th, sh, 0.994, fm);
                if !sq.is_empty() {
                    pools.push(TiltedPool {
                        family: "flush",
                        deg,
                        squares: sq,
                    });
                }
            }
        }
        for &sh in &[0.0f64, 0.5] {
            let sq = build_wall_flush_strip(0.0, l_box, 0.0, l_box, th, sh, 1.000, 0);
            if !sq.is_empty() {
                pools.push(TiltedPool {
                    family: "flush",
                    deg,
                    squares: sq,
                });
            }
        }
    }

    // Pool 2: Full-box rigid rotated lattice
    let lat_degs: [f64; 11] = [
        20.0, 22.62, 24.5, 26.16, 28.07, 33.69, 36.87, 41.0, 42.5, 43.6, 45.0,
    ];
    for deg in lat_degs {
        let th = deg.to_radians();
        for &su in &[0.0f64, 0.33, 0.67] {
            for &sv in &[0.0f64, 0.33, 0.67] {
                let sq = build_rotated_lattice(l_box, th, su, sv, 1.000);
                if !sq.is_empty() {
                    pools.push(TiltedPool {
                        family: "lattice",
                        deg,
                        squares: sq,
                    });
                }
            }
        }
        for &su in &[0.0f64, 0.5] {
            for &sv in &[0.0f64, 0.5] {
                let sq = build_rotated_lattice(l_box, th, su, sv, 0.994);
                if !sq.is_empty() {
                    pools.push(TiltedPool {
                        family: "lattice",
                        deg,
                        squares: sq,
                    });
                }
            }
        }
    }

    // Pool 3: Full-box Same-Sign L-Miter composite via +90 deg CCW rotation (x, y) -> (l_box - y, x)
    let lm_degs: [f64; 10] = [
        16.0, 17.5, 18.92, 20.5, 22.0, 22.62, 23.7, 24.3, 26.2, 28.07,
    ];
    for deg in lm_degs {
        let th = deg.to_radians();
        for &sh in &[0.0f64, 0.5] {
            let v_full = build_wall_flush_strip(0.0, l_box, 0.0, l_box, th, sh, 0.994, 0);
            let h_full: Vec<Square> = v_full
                .iter()
                .map(|s| Square {
                    x: l_box - s.y,
                    y: s.x,
                    angle: s.angle,
                })
                .collect();
            for &m_off in &[-4.0f64, -2.0, 0.0, 2.0, 4.0] {
                let v_cut: Vec<Square> = v_full
                    .iter()
                    .copied()
                    .filter(|s| s.y >= s.x + m_off)
                    .collect();
                let h_cut: Vec<Square> = h_full
                    .iter()
                    .copied()
                    .filter(|s| s.y < s.x + m_off)
                    .collect();
                let sq = mis_merge_two(&v_cut, &h_cut, 0.993);
                if !sq.is_empty() {
                    pools.push(TiltedPool {
                        family: "lmiter",
                        deg,
                        squares: sq,
                    });
                }
            }
        }
    }

    // Pool 4: Full-box Dual-Angle 2-band composite
    let pairs: [(f64, f64); 9] = [
        (22.3, -22.3),
        (24.3, -24.3),
        (26.2, -26.2),
        (18.0, -26.2),
        (18.0, 26.2),
        (20.5, -24.3),
        (22.3, 45.0),
        (26.2, 45.0),
        (41.0, -41.0),
    ];
    for (d1, d2) in pairs {
        let p1 = build_wall_flush_strip(0.0, l_box, 0.0, l_box, d1.to_radians(), 0.0, 0.994, 0);
        let p2 = build_wall_flush_strip(0.0, l_box, 0.0, l_box, d2.to_radians(), 0.0, 0.994, 0);
        let half = 0.5 * l_box;
        for cut in 0..3u8 {
            let (s1, s2): (Vec<Square>, Vec<Square>) = match cut {
                0 => (
                    p1.iter().copied().filter(|s| s.x < half).collect(),
                    p2.iter().copied().filter(|s| s.x >= half).collect(),
                ),
                1 => (
                    p1.iter().copied().filter(|s| s.y < half).collect(),
                    p2.iter().copied().filter(|s| s.y >= half).collect(),
                ),
                _ => (
                    p1.iter().copied().filter(|s| s.x + s.y < l_box).collect(),
                    p2.iter().copied().filter(|s| s.x + s.y >= l_box).collect(),
                ),
            };
            let sq = mis_merge_two(&s1, &s2, 0.993);
            if !sq.is_empty() {
                pools.push(TiltedPool {
                    family: "twoband",
                    deg: d1,
                    squares: sq,
                });
            }
        }
    }

    pools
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

fn complete_to_n(mut sq: Vec<Square>, n: usize, l_box: f64, deg: f64) -> Vec<Square> {
    if sq.len() > n {
        sq = prune_to_n(sq, n, l_box);
    } else if sq.len() < n {
        let need = n - sq.len();
        let p_tmp = Packing {
            n: sq.len(),
            squares: sq.clone(),
        };
        let voids = find_top_voids(&p_tmp, l_box, 0.20, 4);
        let med_a = deg.to_radians();
        for k in 0..need {
            if let Some(&(vx, vy, _)) = voids.get(k) {
                let a = if k == 0 { 0.0 } else { med_a };
                sq.push(Square {
                    x: vx,
                    y: vy,
                    angle: a,
                });
            } else {
                sq.push(Square {
                    x: 0.5 * l_box,
                    y: 0.5 * l_box,
                    angle: 0.0,
                });
            }
        }
    }
    sq
}

pub fn run_shear_forge(
    store_dir: &Path,
    ns: &[usize],
    max_milp: usize,
    max_relax: usize,
    l_margin: f64,
    threads: usize,
    clearance: f64,
    export_smlt: Option<&Path>,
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
                println!("[shear-forge] n={:4} missing in store, skip", n);
                continue;
            }
        };
        let cur_l = *cur_l;
        let lb_l = (n as f64).sqrt();
        let target_ls = [
            (cur_l - 0.005).max(lb_l + 1e-5),
            (cur_l - l_margin).max(lb_l + 1e-5),
        ];

        let global_best_raw = AtomicUsize::new(0);
        let total_pools_cnt = AtomicUsize::new(0);
        let total_pairs_cnt = AtomicUsize::new(0);
        let mut all_hits: Vec<SeamHit> = Vec::new();

        // Phase 1: Exact Bipartite Sawtooth-Seam MIS across target_ls x pools x U partitions x ov_tol in {0.0, 0.045, 0.075, 0.105}
        for &l_box in &target_ls {
            let t_pools = generate_tilted_pools(l_box);
            let u_parts = build_upright_partitions(l_box);
            total_pools_cnt.fetch_add(t_pools.len(), Ordering::Relaxed);
            total_pairs_cnt.fetch_add(t_pools.len() * u_parts.len() * 4, Ordering::Relaxed);

            let cell = 1.5f64;
            let hits_l: Vec<SeamHit> = pool.install(|| {
                t_pools
                    .par_iter()
                    .flat_map_iter(|tp| {
                        let nt = tp.squares.len();
                        let mut t_grid: HashMap<(i32, i32), Vec<usize>> = HashMap::with_capacity(nt);
                        for (ti, s) in tp.squares.iter().enumerate() {
                            t_grid
                                .entry(((s.x / cell).floor() as i32, (s.y / cell).floor() as i32))
                                .or_default()
                                .push(ti);
                        }
                        let mut local_hits: Vec<SeamHit> = Vec::new();
                        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nt];

                        for (u_name, u_sq) in &u_parts {
                            let nu = u_sq.len();
                            for &ov_tol in &[0.0f64, 0.045f64, 0.075f64, 0.105f64] {
                                let side_check = (1.0 - ov_tol).max(0.5);
                                for row in &mut adj {
                                    row.clear();
                                }
                                for (ui, &su) in u_sq.iter().enumerate() {
                                    let gx = (su.x / cell).floor() as i32;
                                    let gy = (su.y / cell).floor() as i32;
                                    for ox in -1..=1 {
                                        for oy in -1..=1 {
                                            if let Some(bkt) = t_grid.get(&(gx + ox, gy + oy)) {
                                                for &ti in bkt {
                                                    let st = tp.squares[ti];
                                                    if (st.x - su.x).abs() < 1.45
                                                        && (st.y - su.y).abs() < 1.45
                                                        && sat_overlap_exact(st, su, side_check) > 0.0
                                                    {
                                                        adj[ti].push(ui);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                let (keep_t, keep_u) = bipartite_mis(nt, nu, &adj);
                                let total = keep_t.len() + keep_u.len();
                                global_best_raw.fetch_max(total, Ordering::Relaxed);
                                if total + 1 >= n {
                                    let mut t_sub = Vec::with_capacity(keep_t.len());
                                    for ti in keep_t {
                                        t_sub.push(tp.squares[ti]);
                                    }
                                    let mut sq = Vec::with_capacity(total);
                                    sq.extend_from_slice(&t_sub);
                                    for ui in keep_u {
                                        sq.push(u_sq[ui]);
                                    }
                                    let deficit = (n as i32 - total as i32).max(0);
                                    local_hits.push(SeamHit {
                                        family: tp.family,
                                        deg: tp.deg,
                                        u_name: u_name.clone(),
                                        l_box,
                                        ov_tol,
                                        total_raw: total,
                                        deficit,
                                        t_squares: t_sub,
                                        squares: sq,
                                    });
                                }
                            }
                        }
                        local_hits
                    })
                    .collect()
            });
            all_hits.extend(hits_l);
        }

        let n_pools = total_pools_cnt.load(Ordering::Relaxed);
        let n_pairs = total_pairs_cnt.load(Ordering::Relaxed);
        let best_raw_all = global_best_raw.load(Ordering::Relaxed);
        let n_hits = all_hits.len();

        // Partition into 6 angle bands: b0:<19, b1:19..23, b2:23..27, b3:27..34, b4:34..42.5, b5:>=42.5
        let band_of = |deg: f64| -> usize {
            if deg < 19.0 {
                0
            } else if deg < 23.0 {
                1
            } else if deg < 27.0 {
                2
            } else if deg < 34.0 {
                3
            } else if deg < 42.5 {
                4
            } else {
                5
            }
        };
        let mut bands: [Vec<SeamHit>; 6] = [
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ];
        for h in all_hits {
            bands[band_of(h.deg)].push(h);
        }
        for b in &mut bands {
            b.sort_by(|a, b| {
                a.deficit
                    .cmp(&b.deficit)
                    .then_with(|| a.ov_tol.partial_cmp(&b.ov_tol).unwrap_or(std::cmp::Ordering::Equal))
                    .then_with(|| a.l_box.partial_cmp(&b.l_box).unwrap_or(std::cmp::Ordering::Equal))
            });
        }

        // Enforce >=80% non-45 deg quota (cap b5 at max_relax / 5), round-robin across b0..b4
        let cap_b5 = max_relax / 5;
        let mut bucket_cnt: HashMap<(&'static str, i32, String), usize> = HashMap::new();
        let mut selected: Vec<SeamHit> = Vec::with_capacity(max_relax);
        let mut milp_seeds: Vec<(&'static str, f64, f64, Vec<Square>)> = Vec::new();
        let mut seen_t_sig: HashSet<(&'static str, i32, usize, i32)> = HashSet::new();
        let milp_cap = max_milp.min(24);
        let mut idx_b = [0usize; 6];
        let mut b5_taken = 0usize;

        while selected.len() < max_relax {
            let mut progressed = false;
            for bi in 0..5usize {
                while idx_b[bi] < bands[bi].len() {
                    let h = bands[bi][idx_b[bi]].clone();
                    idx_b[bi] += 1;
                    let dk = h.deg.round() as i32;
                    if milp_seeds.len() < milp_cap && h.t_squares.len() >= 15 {
                        let sig = (
                            h.family,
                            dk,
                            h.t_squares.len(),
                            (h.l_box * 1000.0).round() as i32,
                        );
                        if seen_t_sig.insert(sig) {
                            milp_seeds.push((h.family, h.deg, h.l_box, h.t_squares.clone()));
                        }
                    }
                    let bkey = (h.family, dk, h.u_name.clone());
                    let cnt = bucket_cnt.entry(bkey).or_insert(0);
                    if *cnt < 2 {
                        *cnt += 1;
                        selected.push(h);
                        progressed = true;
                        break;
                    }
                }
                if selected.len() >= max_relax {
                    break;
                }
            }
            if !progressed {
                break;
            }
        }
        // Add up to cap_b5 from band 5 (45 deg)
        while selected.len() < max_relax && b5_taken < cap_b5 && idx_b[5] < bands[5].len() {
            let h = bands[5][idx_b[5]].clone();
            idx_b[5] += 1;
            let dk = h.deg.round() as i32;
            let bkey = (h.family, dk, h.u_name.clone());
            let cnt = bucket_cnt.entry(bkey).or_insert(0);
            if *cnt < 2 {
                *cnt += 1;
                selected.push(h);
                b5_taken += 1;
            }
        }
        // If non-45 deg bands were completely exhausted, allow remaining b5 to fill leftover slots
        while selected.len() < max_relax && idx_b[5] < bands[5].len() {
            let h = bands[5][idx_b[5]].clone();
            idx_b[5] += 1;
            let dk = h.deg.round() as i32;
            let bkey = (h.family, dk, h.u_name.clone());
            let cnt = bucket_cnt.entry(bkey).or_insert(0);
            if *cnt < 2 {
                *cnt += 1;
                selected.push(h);
            }
        }

        // Phase 2: Optional 4-corner clique MILP boost on top distinct non-45 deg tilted subsets
        let milp_boost: Vec<RelaxCand> = if !milp_seeds.is_empty() {
            pool.install(|| {
                milp_seeds
                    .into_par_iter()
                    .map_init(
                        || HighsMipCtx::new(0.25),
                        |mip, (family, deg, l_box, t_sub)| {
                            let up = milp_upright_refill(mip, &t_sub, l_box, 0.025);
                            let total = t_sub.len() + up.len();
                            if total + 1 < n {
                                return None;
                            }
                            let mut sq = Vec::with_capacity(total);
                            sq.extend_from_slice(&t_sub);
                            sq.extend_from_slice(&up);
                            let deficit = (n as i32 - total as i32).max(0);
                            Some(RelaxCand {
                                family,
                                deg,
                                u_name: "milp".to_string(),
                                l_box,
                                ov_tol: 0.025,
                                total_raw: total,
                                deficit,
                                squares: complete_to_n(sq, n, l_box, deg),
                            })
                        },
                    )
                    .filter_map(|x| x)
                    .collect()
            })
        } else {
            Vec::new()
        };

        let mut relax_queue: Vec<RelaxCand> = Vec::with_capacity(selected.len() + milp_boost.len());
        for h in selected {
            relax_queue.push(RelaxCand {
                family: h.family,
                deg: h.deg,
                u_name: h.u_name,
                l_box: h.l_box,
                ov_tol: h.ov_tol,
                total_raw: h.total_raw,
                deficit: h.deficit,
                squares: complete_to_n(h.squares, n, h.l_box, h.deg),
            });
        }
        // Keep all milp_boost plus non-45 priority order up to max_relax
        relax_queue.extend(milp_boost);
        relax_queue.truncate(max_relax);
        let n_rel = relax_queue.len();

        if let Some(smlt_path) = export_smlt {
            use std::io::Write;
            let mut f = std::fs::File::create(smlt_path)
                .map_err(|e| format!("create smlt {}: {}", smlt_path.display(), e))?;
            let magic: u32 = 0x534D4C54;
            f.write_all(&magic.to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&(n as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            f.write_all(&(n_rel as u32).to_le_bytes()).map_err(|e| e.to_string())?;
            for mc in &relax_queue {
                let (min_x, min_y, _, _) = bounding_box(&mc.squares);
                for s in &mc.squares {
                    let x = (s.x - min_x) as f32;
                    let y = (s.y - min_y) as f32;
                    let a = s.angle as f32;
                    f.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
                    f.write_all(&y.to_le_bytes()).map_err(|e| e.to_string())?;
                    f.write_all(&a.to_le_bytes()).map_err(|e| e.to_string())?;
                }
            }
            println!(
                "[shear-forge] n={:4} exported {} SMLT seeds (pools={} hits={} best_raw={}) -> {} | {:.1}s",
                n,
                n_rel,
                n_pools,
                n_hits,
                best_raw_all,
                smlt_path.display(),
                t0.elapsed().as_secs_f64()
            );
            continue;
        }

        // Phase 3: Upgraded 4-stage unfrozen f64 L-BFGS seam melt -> feasible center-inflation -> HiGHS SLP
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

                        // Stage 1: wide soft melt so tilted lanes can bend 1.5-3 deg
                        lbfgs.minimize_fixed_l(&mut x, n, cur_l + 0.08, &params_soft, 240, 1e-10);
                        // Stage 2a & 2b: two-step joint (x, y, theta, L) compaction
                        let mut l_cur = measure_side(&Packing::from_vec(n, &x)).max(cur_l + 0.02);
                        lbfgs.minimize_joint_l(&mut x, n, &mut l_cur, &params_mid, 0.040, 220);
                        lbfgs.minimize_joint_l(&mut x, n, &mut l_cur, &params_mid, 0.015, 200);
                        // Stage 3: sharp feasibility polish
                        let l_s3 = measure_side(&Packing::from_vec(n, &x)).max(lb_l) + 0.002;
                        lbfgs.minimize_fixed_l(&mut x, n, l_s3, &params_sharp, 220, 1e-12);

                        let mut p_rel = Packing::from_vec(n, &x);
                        let mut ov = max_overlap(&p_rel.squares, 0.0);
                        let l_m = measure_side(&p_rel);
                        if ov >= 0.030 || l_m >= cur_l + 0.08 {
                            return None;
                        }

                        for _ in 0..3 {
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

                        let res = slp_compact_with_ctx(ctx, &p_rel, clearance, 160, 0.020, 1e-11)?;
                        if max_overlap(&res.packing.squares, 0.0) <= 0.0 {
                            slp_cnt.fetch_add(1, Ordering::Relaxed);
                            let tag = format!(
                                "sforge_{}_d{:.1}_{}_ov{:.2}_raw{}",
                                mc.family, mc.deg, mc.u_name, mc.ov_tol, mc.total_raw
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
                "[shear-forge] n={:4} cur={:.6} pools={} pairs={} hits={} best_raw={} rel={} slp_ok={} best_L={:.6} (delta={:+.6}) [{}] wins={} | {:.1}s",
                n, cur_l, n_pools, n_pairs, n_hits, best_raw_all, n_rel, n_slp, bl, bl - cur_l, btag, winners.len(), t0.elapsed().as_secs_f64()
            );
        } else {
            println!(
                "[shear-forge] n={:4} cur={:.6} pools={} pairs={} hits={} best_raw={} rel={} slp_ok={} best_L=n/a wins=0 | {:.1}s",
                n, cur_l, n_pools, n_pairs, n_hits, best_raw_all, n_rel, n_slp, t0.elapsed().as_secs_f64()
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shear_forge_smoke() {
        let l_box = 15.65;
        let parts = build_upright_partitions(l_box);
        assert!(!parts.is_empty(), "no upright partitions built");
        for (name, sq) in &parts {
            let ov = max_overlap(sq, 0.0);
            assert!(ov <= 1e-9, "upright partition {} has overlap {}", name, ov);
        }

        let v = build_wall_flush_strip(0.0, l_box, 0.0, l_box, 22.62f64.to_radians(), 0.0, 1.0, 0);
        assert!(v.len() >= 100, "wall flush strip too small: {}", v.len());
        assert!(max_overlap(&v, 0.0) <= 0.001, "strip internal overlap!");

        let lat = build_rotated_lattice(l_box, 26.16f64.to_radians(), 0.0, 0.0, 1.0);
        assert!(lat.len() >= 100, "rotated lattice too small: {}", lat.len());
        assert!(max_overlap(&lat, 0.0) <= 0.001, "lattice internal overlap!");

        let h: Vec<Square> = v
            .iter()
            .map(|s| Square {
                x: l_box - s.y,
                y: s.x,
                angle: s.angle,
            })
            .collect();
        let vc: Vec<Square> = v.iter().copied().filter(|s| s.y >= s.x).collect();
        let hc: Vec<Square> = h.iter().copied().filter(|s| s.y < s.x).collect();
        let lm = mis_merge_two(&vc, &hc, 0.9995);
        assert!(max_overlap(&lm, 0.0) <= 0.001, "lmiter merge overlap too high!");

        let store_dir = Path::new("../solutions/best");
        if store_dir.exists() {
            let out_jsonl = Path::new("/tmp/test_shear_forge.jsonl");
            let _ = std::fs::remove_file(out_jsonl);
            let res = run_shear_forge(store_dir, &[100], 16, 8, 0.002, 4, 1.5e-13, None, out_jsonl);
            assert!(res.is_ok(), "shear_forge smoke failed: {:?}", res.err());
            let _ = std::fs::remove_file(out_jsonl);
        }
    }
}
