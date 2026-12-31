use crate::band_seeds::bipartite_mis;
use crate::closure::load_all_store;
use crate::forge::LaneGrid;
use crate::geom::{max_overlap, sat_overlap_exact};
use crate::model::{normalize_angle, Packing, Square};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::fs;
use std::path::Path;

pub const CAVF_MAGIC: u32 = 0x4341_5646;
pub const MAX_CAV_M: usize = 640;

#[derive(Clone, Debug)]
pub struct CavityRecord {
    pub n_free: usize,
    pub n_bnd: usize,
    pub n_guard: usize,
    pub n_deep: usize,
    pub l_tgt: f32,
    pub tag_id: u32,
    /// Ordered strictly: `[0..n_free)` free, `[n_free..n_free+n_bnd)` bnd,
    /// `[n_free+n_bnd..M)` guard, `[M..n_total)` deep.
    pub squares: Vec<Square>,
}

#[derive(Clone, Copy, Debug)]
enum CurvedMode {
    Band1D {
        deg: f64,
        alpha: f64,
        diag_sign: i32,
    },
    LChannel {
        deg1: f64,
        deg2: f64,
        alpha: f64,
        miter_offset: f64,
    },
    OppCorner {
        deg1: f64,
        deg2: f64,
        alpha: f64,
    },
}

impl CurvedMode {
    fn eval_angle_rad(self, x: f64, y: f64, l_tgt: f64) -> f64 {
        let inv_l = 1.0 / l_tgt.max(1.0);
        let nx = (x * inv_l).clamp(0.0, 1.0);
        let ny = (y * inv_l).clamp(0.0, 1.0);
        let wall_x = (2.0 * (nx - 0.5)).abs().powi(2);
        let wall_y = (2.0 * (ny - 0.5)).abs().powi(2);

        let deg = match self {
            CurvedMode::Band1D {
                deg,
                alpha,
                diag_sign,
            } => {
                let a_eff = alpha.clamp(0.0, 0.25);
                let wf = if diag_sign == 0 {
                    wall_x.max(wall_y)
                } else {
                    0.5 * (wall_x + wall_y)
                };
                deg * (1.0 - a_eff * wf)
            }
            CurvedMode::LChannel {
                deg1,
                deg2,
                alpha,
                miter_offset,
            } => {
                let a_eff = alpha.clamp(0.0, 0.25);
                // Smooth blend across y - x = miter_offset: vertical arm (x < y) -> deg1, horizontal arm -> deg2
                let s = (y - x - miter_offset) / 1.8;
                let w1 = 0.5 * (1.0 + s.tanh());
                let base = w1 * deg1 + (1.0 - w1) * deg2;
                let end_taper = w1 * wall_y + (1.0 - w1) * wall_x;
                base * (1.0 - a_eff * end_taper)
            }
            CurvedMode::OppCorner { deg1, deg2, alpha } => {
                let a_eff = alpha.clamp(0.0, 0.25);
                let s = ((x + y) - l_tgt) / 2.2;
                let w2 = 0.5 * (1.0 + s.tanh());
                let base = (1.0 - w2) * deg1 + w2 * deg2;
                let wf = 0.5 * (wall_x + wall_y);
                base * (1.0 - a_eff * wf)
            }
        };
        normalize_angle(deg.to_radians())
    }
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

fn load_pub_best(path: &Path) -> Result<Vec<f64>, String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("read pub-best {}: {}", path.display(), e))?;
    let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| format!("parse pub-best: {}", e))?;
    let arr = v.as_array().ok_or("pub-best is not JSON array")?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = if let Some(num) = item.as_f64() {
            num
        } else if let Some(s) = item.as_str() {
            s.parse::<f64>().unwrap_or(f64::NAN)
        } else if let Some(obj) = item.as_object() {
            obj.get("L")
                .and_then(|x| x.as_f64())
                .unwrap_or(f64::NAN)
        } else {
            f64::NAN
        };
        out.push(f);
    }
    Ok(out)
}

/// Preserve existing upright squares (keeping verbatim small angles and exact in-bounds positions);
/// only drop colliding pairs with `sat_overlap_exact(a, b, 1.0) > 1e-6`.
fn enforce_zero_upright_overlap(mut u_all: Vec<Square>, l_tgt: f64) -> Vec<Square> {
    let lo = 0.5;
    let hi = (l_tgt - 0.5).max(0.5);
    u_all.retain_mut(|s| {
        let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
        if s.x < r - 1e-3 || s.x > l_tgt - r + 1e-3 || s.y < r - 1e-3 || s.y > l_tgt - r + 1e-3 {
            return false;
        }
        if s.x < lo - 1e-4 {
            s.x = lo;
        } else if s.x > hi + 1e-4 {
            s.x = hi;
        }
        if s.y < lo - 1e-4 {
            s.y = lo;
        } else if s.y > hi + 1e-4 {
            s.y = hi;
        }
        true
    });

    // Iteratively drop the upright square with the highest exact overlap sum (> 1e-6) until feasible.
    loop {
        let m = u_all.len();
        if m <= 1 {
            break;
        }
        let mut worst_i = usize::MAX;
        let mut worst_sum = 0.0f64;
        for i in 0..m {
            let a = u_all[i];
            let mut sum = 0.0;
            for j in 0..m {
                if i == j {
                    continue;
                }
                let b = u_all[j];
                if (a.x - b.x).abs() < 1.05 && (a.y - b.y).abs() < 1.05 {
                    let ov = sat_overlap_exact(a, b, 1.0);
                    if ov > 1e-6 {
                        sum += ov;
                    }
                }
            }
            if sum > worst_sum {
                worst_sum = sum;
                worst_i = i;
            }
        }
        if worst_i == usize::MAX {
            break;
        }
        u_all.swap_remove(worst_i);
    }
    u_all
}

/// Partition verified zero-overlap upright set into `(u_bnd, u_guard, u_deep)`.
fn partition_upright(
    u_all: &[Square],
    initial_free: &[Square],
    l_tgt: f64,
) -> (Vec<Square>, Vec<Square>, Vec<Square>) {
    let m = u_all.len();
    let mut is_bnd = vec![false; m];
    let lo = 0.5 - 1e-3;
    let hi = l_tgt - 0.5 + 1e-3;
    let dirs = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)];

    for (i, u) in u_all.iter().enumerate() {
        let mut exposed = false;
        for &(dx, dy) in &dirs {
            let px = u.x + dx;
            let py = u.y + dy;
            if px >= lo && px <= hi && py >= lo && py <= hi {
                let has_nbr = u_all.iter().enumerate().any(|(j, v)| {
                    j != i && (v.x - px).abs() < 0.55 && (v.y - py).abs() < 0.55
                        && (v.x - px).hypot(v.y - py) < 1.08 - 0.5 // neighbor close to probe site
                });
                let has_exact_nbr = u_all.iter().enumerate().any(|(j, v)| {
                    if j == i {
                        return false;
                    }
                    let ddx = v.x - u.x;
                    let ddy = v.y - u.y;
                    let along = ddx * dx + ddy * dy;
                    let perp = (ddx * dy - ddy * dx).abs();
                    along > 0.3 && along < 1.18 && perp < 0.68
                });
                if !(has_nbr || has_exact_nbr) {
                    exposed = true;
                    break;
                }
            }
        }
        if !exposed && !initial_free.is_empty() {
            exposed = initial_free
                .iter()
                .any(|f| (u.x - f.x).hypot(u.y - f.y) < 1.85);
        }
        is_bnd[i] = exposed;
    }

    let mut is_guard = vec![false; m];
    for i in 0..m {
        if is_bnd[i] {
            continue;
        }
        let u = u_all[i];
        if u_all
            .iter()
            .enumerate()
            .any(|(j, b)| is_bnd[j] && (u.x - b.x).hypot(u.y - b.y) < 1.55)
        {
            is_guard[i] = true;
        }
    }

    let mut u_bnd = Vec::new();
    let mut u_guard = Vec::new();
    let mut u_deep = Vec::new();
    for (i, &u) in u_all.iter().enumerate() {
        if is_bnd[i] {
            u_bnd.push(u);
        } else if is_guard[i] {
            u_guard.push(u);
        } else {
            u_deep.push(u);
        }
    }
    (u_bnd, u_guard, u_deep)
}

fn shift_uprights_from_current(p_cur: &Packing, cur_l: f64, l_tgt: f64) -> Vec<Square> {
    let mut c = p_cur.clone();
    c.canonicalize();
    let delta = l_tgt - cur_l;
    let half = 0.5 * cur_l;
    let mut upr = Vec::with_capacity(p_cur.n);
    for s in &c.squares {
        if wrap_pi4(s.angle).abs() < 2.0_f64.to_radians() {
            let x = if s.x >= half { s.x + delta } else { s.x };
            let y = if s.y >= half { s.y + delta } else { s.y };
            upr.push(Square {
                x,
                y,
                angle: s.angle,
            });
        }
    }
    enforce_zero_upright_overlap(upr, l_tgt)
}

fn erode_uprights(u_all: &[Square], layers: usize, left_bottom_only: bool, l_tgt: f64) -> Vec<Square> {
    let mut cur = u_all.to_vec();
    for _ in 0..layers {
        let (bnd, _, _) = partition_upright(&cur, &[], l_tgt);
        let bnd_set: Vec<(f64, f64)> = bnd
            .iter()
            .filter(|s| {
                if left_bottom_only {
                    s.x <= 0.55 * l_tgt || s.y <= 0.55 * l_tgt
                } else {
                    true
                }
            })
            .map(|s| (s.x, s.y))
            .collect();
        cur.retain(|s| {
            !bnd_set
                .iter()
                .any(|&(bx, by)| (s.x - bx).abs() < 1e-6 && (s.y - by).abs() < 1e-6)
        });
    }
    enforce_zero_upright_overlap(cur, l_tgt)
}

fn prune_cavity_free(mut free: Vec<Square>, u_all: &[Square], target_t: usize, l_tgt: f64) -> Vec<Square> {
    let lo = 0.5;
    let hi = (l_tgt - 0.5).max(0.5);
    while free.len() > target_t {
        let m = free.len();
        let mut worst_i = 0usize;
        let mut worst_sc = f64::NEG_INFINITY;
        for i in 0..m {
            let a = free[i];
            let mut ov = 0.0;
            for j in 0..m {
                if i == j {
                    continue;
                }
                let b = free[j];
                if (a.x - b.x).abs() < 1.45 && (a.y - b.y).abs() < 1.45 {
                    let o = sat_overlap_exact(a, b, 1.0);
                    if o > 0.0 {
                        ov += o;
                    }
                }
            }
            for u in u_all {
                if (a.x - u.x).abs() < 1.45 && (a.y - u.y).abs() < 1.45 {
                    let o = sat_overlap_exact(a, *u, 1.0);
                    if o > 0.0 {
                        ov += o * 1.4;
                    }
                }
            }
            let r = 0.5 * (a.angle.cos().abs() + a.angle.sin().abs());
            let prot = (r - a.x)
                .max(a.x + r - l_tgt)
                .max(r - a.y)
                .max(a.y + r - l_tgt)
                .max(0.0);
            let sc = ov + 2.0 * prot + if a.x < lo || a.x > hi || a.y < lo || a.y > hi { 10.0 } else { 0.0 };
            if sc > worst_sc {
                worst_sc = sc;
                worst_i = i;
            }
        }
        free.swap_remove(worst_i);
    }
    free
}

fn resolve_seam_mis(t1: Vec<Square>, t2: Vec<Square>) -> Vec<Square> {
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); t1.len()];
    for (ai, &a) in t1.iter().enumerate() {
        for (bi, &b) in t2.iter().enumerate() {
            if (a.x - b.x).abs() < 1.45 && (a.y - b.y).abs() < 1.45 {
                if sat_overlap_exact(a, b, 0.975) > 0.0 {
                    adj[ai].push(bi);
                }
            }
        }
    }
    let (keep_a, keep_b) = bipartite_mis(t1.len(), t2.len(), &adj);
    let mut merged = Vec::with_capacity(keep_a.len() + keep_b.len());
    for ai in keep_a {
        merged.push(t1[ai]);
    }
    for bi in keep_b {
        merged.push(t2[bi]);
    }
    merged
}

fn best_clipped_lane_squares(
    l_tgt: f64,
    deg: f64,
    iface_tol: f64,
    transpose: bool,
    clip_plane: Option<(f64, f64, f64)>,
    u_all: &[Square],
    n_v0: usize,
) -> Vec<Square> {
    let mut best_v0 = 0.0;
    let mut best_cnt = 0usize;
    for iv in 0..n_v0 {
        let v0 = iv as f64 / n_v0 as f64;
        let g = LaneGrid::new(l_tgt, deg, v0, iface_tol, transpose, clip_plane);
        let c = g.count_avoiding(u_all);
        if c > best_cnt {
            best_cnt = c;
            best_v0 = v0;
        }
    }
    let g_best = LaneGrid::new(l_tgt, deg, best_v0, iface_tol, transpose, clip_plane);
    g_best.extract_squares_avoiding(u_all)
}

fn seed_curved_cavity(
    u_all: &[Square],
    target_t: usize,
    l_tgt: f64,
    spec: CurvedMode,
    _rng: &mut ChaCha8Rng,
) -> Vec<Square> {
    if target_t == 0 {
        return Vec::new();
    }
    let iface_tol = 0.025;
    let mut free: Vec<Square> = match spec {
        CurvedMode::Band1D { deg, .. } => {
            let sq_a = best_clipped_lane_squares(l_tgt, deg, iface_tol, false, None, u_all, 20);
            if deg.abs() < 35.0 {
                let sq_b = best_clipped_lane_squares(l_tgt, deg, iface_tol, true, None, u_all, 20);
                if sq_b.len() > sq_a.len() { sq_b } else { sq_a }
            } else {
                sq_a
            }
        }
        CurvedMode::LChannel {
            deg1,
            deg2,
            miter_offset,
            ..
        } => {
            let t1 = best_clipped_lane_squares(
                l_tgt,
                deg1,
                iface_tol,
                false,
                Some((1.0, -1.0, -miter_offset + 1.4)),
                u_all,
                10,
            );
            let t2 = best_clipped_lane_squares(
                l_tgt,
                deg2,
                iface_tol,
                true,
                Some((1.0, -1.0, miter_offset + 1.4)),
                u_all,
                10,
            );
            resolve_seam_mis(t1, t2)
        }
        CurvedMode::OppCorner { deg1, deg2, .. } => {
            let t1 = best_clipped_lane_squares(
                l_tgt,
                deg1,
                iface_tol,
                false,
                Some((1.0, 1.0, l_tgt + 1.4)),
                u_all,
                10,
            );
            let t2 = best_clipped_lane_squares(
                l_tgt,
                deg2,
                iface_tol,
                false,
                Some((-1.0, -1.0, -l_tgt + 1.4)),
                u_all,
                10,
            );
            resolve_seam_mis(t1, t2)
        }
    };

    // Apply gentle end-taper (alpha already clamped to 0..0.25 inside eval_angle_rad) near outer wall ends
    let alpha = match spec {
        CurvedMode::Band1D { alpha, .. }
        | CurvedMode::LChannel { alpha, .. }
        | CurvedMode::OppCorner { alpha, .. } => alpha.clamp(0.0, 0.25),
    };
    if alpha > 1e-6 {
        let inv_l = 1.0 / l_tgt.max(1.0);
        for s in &mut free {
            let nx = (s.x * inv_l).clamp(0.0, 1.0);
            let ny = (s.y * inv_l).clamp(0.0, 1.0);
            let wx = (2.0 * (nx - 0.5)).abs().powi(2);
            let wy = (2.0 * (ny - 0.5)).abs().powi(2);
            let wf = match spec {
                CurvedMode::Band1D { diag_sign: 0, .. } => wx.max(wy),
                _ => 0.5 * (wx + wy),
            };
            if wf > 0.45 {
                let scale = 1.0 - alpha * ((wf - 0.45) / 0.55);
                s.angle = normalize_angle(wrap_pi4(s.angle) * scale);
            }
        }
    }

    // If short, fill ONLY the small residual deficit with farthest-point voids inside the cavity.
    if free.len() < target_t {
        let step = 0.35;
        let ng = ((l_tgt - 1.0) / step).max(2.0).ceil() as usize;
        let mut grid_pts: Vec<(f64, f64, f64)> = Vec::new();
        for iy in 0..=ng {
            let y = 0.52 + (iy as f64 / ng as f64) * (l_tgt - 1.04).max(0.0);
            for ix in 0..=ng {
                let x = 0.52 + (ix as f64 / ng as f64) * (l_tgt - 1.04).max(0.0);
                let d_u2 = u_all
                    .iter()
                    .map(|sq| (sq.x - x) * (sq.x - x) + (sq.y - y) * (sq.y - y))
                    .fold(f64::INFINITY, f64::min);
                if d_u2 < 0.65 * 0.65 {
                    continue;
                }
                grid_pts.push((x, y, d_u2));
            }
        }
        while free.len() < target_t {
            let mut best_d2 = -1.0f64;
            let mut best_xy = (0.5 * l_tgt, 0.5 * l_tgt);
            for &(x, y, d_u2) in &grid_pts {
                let d_p2 = free
                    .iter()
                    .map(|sq| (sq.x - x) * (sq.x - x) + (sq.y - y) * (sq.y - y))
                    .fold(f64::INFINITY, f64::min);
                let md2 = d_u2.min(d_p2);
                if md2 > best_d2 {
                    best_d2 = md2;
                    best_xy = (x, y);
                }
            }
            free.push(Square {
                x: best_xy.0,
                y: best_xy.1,
                angle: spec.eval_angle_rad(best_xy.0, best_xy.1, l_tgt),
            });
            if grid_pts.is_empty() {
                break;
            }
        }
    }

    if free.len() > target_t {
        free = prune_cavity_free(free, u_all, target_t, l_tgt);
    }
    free
}

fn try_build_cavity(
    n_total: usize,
    l_tgt: f64,
    u_raw: Vec<Square>,
    spec: CurvedMode,
    tag_id: u32,
    rng: &mut ChaCha8Rng,
) -> Option<CavityRecord> {
    let u_all = enforce_zero_upright_overlap(u_raw, l_tgt);
    if u_all.len() >= n_total {
        return None;
    }
    let n_free = n_total - u_all.len();
    if n_free < 12 {
        return None;
    }
    let free = seed_curved_cavity(&u_all, n_free, l_tgt, spec, rng);
    if free.len() != n_free {
        return None;
    }
    let (u_bnd, u_guard, u_deep) = partition_upright(&u_all, &free, l_tgt);
    let m = n_free + u_bnd.len() + u_guard.len();
    if m > MAX_CAV_M {
        return None;
    }
    let mut squares = Vec::with_capacity(n_total);
    squares.extend_from_slice(&free);
    squares.extend_from_slice(&u_bnd);
    squares.extend_from_slice(&u_guard);
    squares.extend_from_slice(&u_deep);
    debug_assert_eq!(squares.len(), n_total);
    Some(CavityRecord {
        n_free,
        n_bnd: u_bnd.len(),
        n_guard: u_guard.len(),
        n_deep: u_deep.len(),
        l_tgt: l_tgt as f32,
        tag_id,
        squares,
    })
}

fn cavity_density_ok(n_total: usize, u_cnt: usize, l_tgt: f64, lo: f64, hi: f64) -> bool {
    if u_cnt >= n_total {
        return false;
    }
    let af = l_tgt * l_tgt - u_cnt as f64;
    if af <= 1.0 {
        return false;
    }
    let rho = (n_total - u_cnt) as f64 / af;
    rho >= lo && rho <= hi
}

fn build_l_channel_upright(k: usize, l_tgt: f64, wx: usize, wy: usize, bevel: usize) -> Vec<Square> {
    let mut u = Vec::with_capacity(k * k);
    let nx = k.saturating_sub(wx);
    let ny = k.saturating_sub(wy);
    let x0 = l_tgt - nx as f64;
    let y0 = l_tgt - ny as f64;
    for r in 0..ny {
        for c in 0..nx {
            // Optional corner bevel on bottom-left inner corner of the TR block
            if r + c < bevel {
                continue;
            }
            u.push(Square {
                x: x0 + c as f64 + 0.5,
                y: y0 + r as f64 + 0.5,
                angle: 0.0,
            });
        }
    }
    u
}

fn build_opp_corner_upright(
    k: usize,
    l_tgt: f64,
    a: usize,
    b: usize,
    c_blk: usize,
    d_blk: usize,
    tl_br: bool,
    bevel: usize,
) -> Vec<Square> {
    let mut u = Vec::with_capacity(k * k);
    if !tl_br {
        // BL block (a x b)
        for r in 0..b {
            for c in 0..a {
                if (a - 1 - c) + (b - 1 - r) < bevel {
                    continue;
                }
                u.push(Square {
                    x: c as f64 + 0.5,
                    y: r as f64 + 0.5,
                    angle: 0.0,
                });
            }
        }
        // TR block (c_blk x d_blk)
        let x0 = l_tgt - c_blk as f64;
        let y0 = l_tgt - d_blk as f64;
        for r in 0..d_blk {
            for c in 0..c_blk {
                if r + c < bevel {
                    continue;
                }
                u.push(Square {
                    x: x0 + c as f64 + 0.5,
                    y: y0 + r as f64 + 0.5,
                    angle: 0.0,
                });
            }
        }
    } else {
        // TL block (a x b)
        let y0_tl = l_tgt - b as f64;
        for r in 0..b {
            for c in 0..a {
                if (a - 1 - c) + r < bevel {
                    continue;
                }
                u.push(Square {
                    x: c as f64 + 0.5,
                    y: y0_tl + r as f64 + 0.5,
                    angle: 0.0,
                });
            }
        }
        // BR block (c_blk x d_blk)
        let x0_br = l_tgt - c_blk as f64;
        for r in 0..d_blk {
            for c in 0..c_blk {
                if c + (d_blk - 1 - r) < bevel {
                    continue;
                }
                u.push(Square {
                    x: x0_br + c as f64 + 0.5,
                    y: r as f64 + 0.5,
                    angle: 0.0,
                });
            }
        }
    }
    u
}

fn build_1band_upright(
    k: usize,
    l_tgt: f64,
    f: f64,
    slope_mode: u8, // 0=diag 1:1, 1=diag 1:2, 2=diag 2:5, 3=vert center, 4=horiz center
    half_width: f64,
) -> Vec<Square> {
    let mut u = Vec::with_capacity(k * k);
    let cx = 0.5 * l_tgt;
    let cy = 0.5 * l_tgt;
    for r in 0..k {
        for c in 0..k {
            let lx = c as f64 + 0.5;
            let ly = r as f64 + 0.5;
            let (dist, right_side) = match slope_mode {
                0 => {
                    let s = (lx + ly - l_tgt) * std::f64::consts::FRAC_1_SQRT_2;
                    (s.abs(), s > 0.0)
                }
                1 => {
                    let norm = (1.0f64 + 4.0).sqrt();
                    let s = (2.0 * (lx - cx) + (ly - cy)) / norm;
                    (s.abs(), s > 0.0)
                }
                2 => {
                    let norm = (4.0f64 + 25.0).sqrt();
                    let s = (5.0 * (lx - cx) + 2.0 * (ly - cy)) / norm;
                    (s.abs(), s > 0.0)
                }
                3 => {
                    let s = lx - cx;
                    (s.abs(), s > 0.0)
                }
                _ => {
                    let s = ly - cy;
                    (s.abs(), s > 0.0)
                }
            };
            if dist >= half_width {
                let x = if slope_mode != 4 && right_side {
                    lx + f
                } else {
                    lx
                };
                let y = if slope_mode == 4 && right_side || (slope_mode <= 2 && right_side) {
                    ly + f
                } else {
                    ly
                };
                u.push(Square { x, y, angle: 0.0 });
            }
        }
    }
    u
}

pub fn generate_cavities(
    p_cur: &Packing,
    cur_l: f64,
    pub_l: f64,
    num_cavities: usize,
    wipe_only: bool,
    seed: u64,
) -> Vec<CavityRecord> {
    let n = p_cur.n;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut cavs: Vec<CavityRecord> = Vec::with_capacity(num_cavities);

    if wipe_only {
        // Sanity benchmark: wipe ONLY cur(n)'s tilted squares, keep cur(n)'s exact upright squares at cur_L.
        let u_cur = shift_uprights_from_current(p_cur, cur_l, cur_l);
        let degs = [
            -26.0, 26.0, -21.5, 21.5, 43.5, -43.5, -35.0, 35.0,
            -24.0, 24.0, -19.0, 19.0, 30.0, -30.0, 41.0, -41.0,
        ];
        let alphas = [0.0, 0.25, 0.50];
        for idx in 0..num_cavities {
            let deg = degs[idx % degs.len()];
            let alpha = alphas[idx % alphas.len()];
            let spec = if idx % 3 == 1 {
                CurvedMode::LChannel {
                    deg1: deg,
                    deg2: -deg,
                    alpha,
                    miter_offset: 0.0,
                }
            } else if idx % 3 == 2 {
                CurvedMode::OppCorner {
                    deg1: deg,
                    deg2: -deg,
                    alpha,
                }
            } else {
                CurvedMode::Band1D {
                    deg,
                    alpha,
                    diag_sign: if deg.abs() >= 30.0 { 1 } else { 0 },
                }
            };
            if let Some(c) = try_build_cavity(n, cur_l, u_cur.clone(), spec, idx as u32, &mut rng) {
                cavs.push(c);
            }
        }
        return cavs;
    }

    let l_targets = if pub_l < cur_l - 1e-6 {
        [pub_l, 0.5 * (pub_l + cur_l)]
    } else {
        [cur_l - 0.002, cur_l - 0.0005]
    };
    let k = (l_targets[0] + 1e-9).floor() as usize;

    // Family A: Eroded Current (target 8 cavities, tag 0..7)
    let fam_a_target = (num_cavities / 4).max(2).min(8);
    let mut fam_a = Vec::new();
    let a_specs = [
        (0usize, false, CurvedMode::LChannel { deg1: 21.0, deg2: -21.0, alpha: 0.45, miter_offset: 0.0 }),
        (0, false, CurvedMode::Band1D { deg: -24.0, alpha: 0.35, diag_sign: 0 }),
        (1, false, CurvedMode::LChannel { deg1: 20.5, deg2: -20.5, alpha: 0.55, miter_offset: 0.0 }),
        (1, false, CurvedMode::OppCorner { deg1: 23.5, deg2: -23.5, alpha: 0.40 }),
        (2, false, CurvedMode::LChannel { deg1: 19.5, deg2: -22.5, alpha: 0.50, miter_offset: 1.0 }),
        (1, true, CurvedMode::Band1D { deg: 22.0, alpha: 0.50, diag_sign: 0 }),
        (1, true, CurvedMode::LChannel { deg1: -20.0, deg2: 20.0, alpha: 0.60, miter_offset: -1.0 }),
        (0, false, CurvedMode::OppCorner { deg1: -25.0, deg2: 25.0, alpha: 0.30 }),
    ];
    for (i, &(layers, lb_only, spec)) in a_specs.iter().enumerate() {
        if fam_a.len() >= fam_a_target {
            break;
        }
        let lt = l_targets[i % 2];
        let u0 = shift_uprights_from_current(p_cur, cur_l, lt);
        let ue = if layers > 0 {
            erode_uprights(&u0, layers, lb_only, lt)
        } else {
            u0
        };
        if let Some(c) = try_build_cavity(n, lt, ue, spec, 100 + i as u32, &mut rng) {
            fam_a.push(c);
        }
    }

    // Family B: Parametric 2-Band L-Channel (target 10 cavities, tag 200+)
    let fam_b_target = (num_cavities * 10 / 32).max(2);
    let mut fam_b = Vec::new();
    let mut b_candidates: Vec<(f64, usize, usize, usize)> = Vec::new();
    let w_lo = 3usize;
    let w_hi = (k / 2 + 2).min(14);
    for wx in w_lo..=w_hi {
        for wy in w_lo..=w_hi {
            if (wx as isize - wy as isize).abs() > 4 {
                continue;
            }
            for &bevel in &[0usize, 1, 2, 3] {
                let u_cnt = build_l_channel_upright(k, l_targets[0], wx, wy, bevel).len();
                if cavity_density_ok(n, u_cnt, l_targets[0], 0.84, 0.945) {
                    let rho = (n - u_cnt) as f64 / (l_targets[0] * l_targets[0] - u_cnt as f64);
                    // Prefer near 0.905-0.925 Champion L-channel density
                    let score = (rho - 0.91).abs() + 0.004 * (wx as isize - wy as isize).unsigned_abs() as f64;
                    b_candidates.push((score, wx, wy, bevel));
                }
            }
        }
    }
    b_candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let b_angles = [
        CurvedMode::LChannel { deg1: 20.5, deg2: -20.5, alpha: 0.55, miter_offset: 0.0 },
        CurvedMode::LChannel { deg1: 21.5, deg2: 21.5, alpha: 0.45, miter_offset: 0.0 },
        CurvedMode::LChannel { deg1: 18.0, deg2: -28.0, alpha: 0.50, miter_offset: -1.0 },
        CurvedMode::LChannel { deg1: -20.0, deg2: 23.0, alpha: 0.65, miter_offset: 0.5 },
        CurvedMode::LChannel { deg1: 23.0, deg2: -19.0, alpha: 0.35, miter_offset: 1.0 },
    ];
    for (i, &(_, wx, wy, bevel)) in b_candidates.iter().enumerate() {
        if fam_b.len() >= fam_b_target {
            break;
        }
        let lt = l_targets[i % 2];
        let u = build_l_channel_upright(k, lt, wx, wy, bevel);
        let spec = b_angles[i % b_angles.len()];
        if let Some(c) = try_build_cavity(n, lt, u, spec, 200 + i as u32, &mut rng) {
            fam_b.push(c);
        }
    }

    // Family C: Parametric Staggered / Opposite-Corner 2-Band (target 8 cavities, tag 300+)
    let fam_c_target = (num_cavities / 4).max(2).min(8);
    let mut fam_c = Vec::new();
    let mut c_candidates: Vec<(f64, usize, usize, usize, usize, bool, usize)> = Vec::new();
    let s_lo = (k / 3).max(4);
    let s_hi = (k * 3 / 4).min(k.saturating_sub(2));
    for a in (s_lo..=s_hi).step_by(2) {
        for c_blk in (s_lo..=s_hi).step_by(2) {
            let b = a.saturating_sub(1).max(3);
            let d_blk = c_blk.saturating_sub(1).max(3);
            for &tl_br in &[false, true] {
                for &bevel in &[0usize, 2] {
                    let u = build_opp_corner_upright(k, l_targets[0], a, b, c_blk, d_blk, tl_br, bevel);
                    if cavity_density_ok(n, u.len(), l_targets[0], 0.83, 0.935) {
                        let rho = (n - u.len()) as f64 / (l_targets[0] * l_targets[0] - u.len() as f64);
                        let score = (rho - 0.895).abs();
                        c_candidates.push((score, a, b, c_blk, d_blk, tl_br, bevel));
                    }
                }
            }
        }
    }
    c_candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let c_angles = [
        CurvedMode::OppCorner { deg1: 23.5, deg2: -23.5, alpha: 0.45 },
        CurvedMode::OppCorner { deg1: 21.5, deg2: 24.5, alpha: 0.35 },
        CurvedMode::OppCorner { deg1: -26.0, deg2: 26.0, alpha: 0.55 },
        CurvedMode::OppCorner { deg1: 19.5, deg2: -24.0, alpha: 0.65 },
    ];
    for (i, &(_, a, b, cb, db, tl_br, bev)) in c_candidates.iter().enumerate() {
        if fam_c.len() >= fam_c_target {
            break;
        }
        let lt = l_targets[i % 2];
        let u = build_opp_corner_upright(k, lt, a, b, cb, db, tl_br, bev);
        let spec = c_angles[i % c_angles.len()];
        if let Some(c) = try_build_cavity(n, lt, u, spec, 300 + i as u32, &mut rng) {
            fam_c.push(c);
        }
    }

    // Family D: Parametric 1-Band Diagonal / Central Channel (target 6 cavities, tag 400+)
    let fam_d_target = num_cavities.saturating_sub(fam_a.len() + fam_b.len() + fam_c.len()).max(2);
    let mut fam_d = Vec::new();
    let mut d_candidates: Vec<(f64, u8, f64)> = Vec::new();
    for slope in 0u8..5u8 {
        let mut hw = 2.0f64;
        while hw <= 8.5 {
            let f = (l_targets[0] - k as f64).max(0.0);
            let u = build_1band_upright(k, l_targets[0], f, slope, hw);
            if cavity_density_ok(n, u.len(), l_targets[0], 0.78, 0.93) {
                let rho = (n - u.len()) as f64 / (l_targets[0] * l_targets[0] - u.len() as f64);
                d_candidates.push(((rho - 0.875).abs(), slope, hw));
            }
            hw += 0.5;
        }
    }
    d_candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let d_degs = [43.5, -24.0, 21.5, -27.0, 35.0, -19.0];
    let d_alphas = [0.0, 0.35, 0.65];
    for (i, &(_, slope, hw)) in d_candidates.iter().enumerate() {
        if fam_d.len() >= fam_d_target {
            break;
        }
        let lt = l_targets[i % 2];
        let f = (lt - k as f64).max(0.0);
        let u = build_1band_upright(k, lt, f, slope, hw);
        let deg = match slope {
            0 => if i % 2 == 0 { 43.5 } else { -43.5 },
            1 => if i % 2 == 0 { -26.5 } else { 26.5 },
            2 => if i % 2 == 0 { -21.5 } else { 21.5 },
            _ => d_degs[i % d_degs.len()],
        };
        let spec = CurvedMode::Band1D {
            deg,
            alpha: d_alphas[i % d_alphas.len()],
            diag_sign: if slope <= 2 { 1 } else { 0 },
        };
        if let Some(c) = try_build_cavity(n, lt, u, spec, 400 + i as u32, &mut rng) {
            fam_d.push(c);
        }
    }

    // Assemble up to num_cavities, topping up from remaining eroded current variants if needed.
    cavs.extend(fam_a);
    cavs.extend(fam_b);
    cavs.extend(fam_c);
    cavs.extend(fam_d);
    let mut fill_idx = 0usize;
    while cavs.len() < num_cavities && fill_idx < 16 {
        let lt = l_targets[fill_idx % 2];
        let u0 = shift_uprights_from_current(p_cur, cur_l, lt);
        let layers = fill_idx % 3;
        let ue = if layers > 0 {
            erode_uprights(&u0, layers, fill_idx % 2 == 1, lt)
        } else {
            u0
        };
        let deg = d_degs[fill_idx % d_degs.len()];
        let spec = CurvedMode::Band1D {
            deg,
            alpha: d_alphas[fill_idx % d_alphas.len()],
            diag_sign: (fill_idx & 1) as i32,
        };
        if let Some(c) = try_build_cavity(n, lt, ue, spec, 500 + fill_idx as u32, &mut rng) {
            cavs.push(c);
        }
        fill_idx += 1;
    }
    cavs.truncate(num_cavities);
    cavs
}

pub fn write_cavf_file(path: &Path, n_total: usize, l_pub: f64, cavs: &[CavityRecord]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(16 + cavs.len() * (24 + n_total * 12));
    bytes.extend_from_slice(&CAVF_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&(n_total as u32).to_le_bytes());
    bytes.extend_from_slice(&(cavs.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&(l_pub as f32).to_le_bytes());

    for c in cavs {
        bytes.extend_from_slice(&(c.n_free as u32).to_le_bytes());
        bytes.extend_from_slice(&(c.n_bnd as u32).to_le_bytes());
        bytes.extend_from_slice(&(c.n_guard as u32).to_le_bytes());
        bytes.extend_from_slice(&(c.n_deep as u32).to_le_bytes());
        bytes.extend_from_slice(&c.l_tgt.to_le_bytes());
        bytes.extend_from_slice(&c.tag_id.to_le_bytes());
        for s in &c.squares {
            bytes.extend_from_slice(&(s.x as f32).to_le_bytes());
            bytes.extend_from_slice(&(s.y as f32).to_le_bytes());
            bytes.extend_from_slice(&(s.angle as f32).to_le_bytes());
        }
    }

    fs::write(path, &bytes).map_err(|e| format!("write cavf {}: {}", path.display(), e))?;
    Ok(())
}

pub fn run_cavity_seeds(
    store_dir: &Path,
    pub_best_path: &Path,
    n: usize,
    num_cavities: usize,
    wipe_only: bool,
    out_bin: &Path,
) -> Result<(), String> {
    let store = load_all_store(store_dir);
    let pub_best = load_pub_best(pub_best_path)?;
    let (p_cur, cur_l) = store
        .get(n)
        .and_then(|o| o.as_ref())
        .ok_or_else(|| format!("n={} not found in store {}", n, store_dir.display()))?;
    let pub_l = pub_best
        .get(n - 1)
        .copied()
        .filter(|x| x.is_finite())
        .unwrap_or(*cur_l);

    let seed = 17_000_003u64 ^ (n as u64 * 1_000_033);
    let cavs = generate_cavities(p_cur, *cur_l, pub_l, num_cavities, wipe_only, seed);
    if cavs.is_empty() {
        return Err(format!("generated 0 valid cavities for n={}", n));
    }
    write_cavf_file(out_bin, n, if wipe_only { *cur_l } else { pub_l }, &cavs)?;

    let max_m = cavs
        .iter()
        .map(|c| c.n_free + c.n_bnd + c.n_guard)
        .max()
        .unwrap_or(0);
    let min_f = cavs.iter().map(|c| c.n_free).min().unwrap_or(0);
    let max_f = cavs.iter().map(|c| c.n_free).max().unwrap_or(0);
    println!(
        "[cavity-seeds] n={:4} wipe={} cavs={} free=[{}..{}] max_M={} cur={:.6} pub={:.6} -> {}",
        n,
        wipe_only,
        cavs.len(),
        min_f,
        max_f,
        max_m,
        cur_l,
        pub_l,
        out_bin.display()
    );
    Ok(())
}

#[derive(Clone, Debug)]
struct WindowDonor {
    donor_m: usize,
    dk: usize,
    ox: f64,
    oy: f64,
    l_new: f64,
    deficit: usize,
    worst_prot: f64,
    rank: f64,
    /// `(square, original_protrusion)` sorted ascending by protrusion
    sorted_sq: Vec<(Square, f64)>,
}

fn find_window_donors(
    store: &[Option<(Packing, f64)>],
    n: usize,
    cur_l: f64,
    max_donors: usize,
) -> Vec<WindowDonor> {
    let k_n = (cur_l + 1e-9).floor() as usize;
    let mut cands: Vec<WindowDonor> = Vec::new();

    for m in (n + 1)..store.len() {
        let Some((p_don, l_m)) = &store[m] else {
            continue;
        };
        let l_m = *l_m;
        let k_m = (l_m + 1e-9).floor() as usize;
        if k_m <= k_n {
            continue;
        }
        let dk = k_m - k_n;
        if dk > 5 {
            continue;
        }
        let l_new = l_m - dk as f64;
        if l_new >= cur_l - 3e-4 || l_new * l_new <= n as f64 {
            continue;
        }

        let mut can = p_don.clone();
        can.canonicalize();
        let mut best_for_m: Option<WindowDonor> = None;

        for &ox in &[0.0, dk as f64] {
            for &oy in &[0.0, dk as f64] {
                let mut sp: Vec<(Square, f64)> = Vec::with_capacity(can.squares.len());
                let mut clean = 0usize;
                for s in &can.squares {
                    let he = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
                    let nx = s.x - ox;
                    let ny = s.y - oy;
                    let prot = (he - nx)
                        .max(nx + he - l_new)
                        .max(he - ny)
                        .max(ny + he - l_new)
                        .max(0.0);
                    if prot <= 1e-4 {
                        clean += 1;
                    }
                    sp.push((
                        Square {
                            x: nx,
                            y: ny,
                            angle: s.angle,
                        },
                        prot,
                    ));
                }
                if sp.len() < n {
                    continue;
                }
                sp.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                let worst_prot = sp[n - 1].1;
                if worst_prot > 0.45 {
                    continue;
                }
                let deficit = n.saturating_sub(clean);
                let rank = worst_prot + 0.06 * (deficit as f64).min(6.0)
                    - 0.5 * (cur_l - l_new).min(0.02);
                let wd = WindowDonor {
                    donor_m: m,
                    dk,
                    ox,
                    oy,
                    l_new,
                    deficit,
                    worst_prot,
                    rank,
                    sorted_sq: sp,
                };
                if best_for_m.as_ref().map_or(true, |b| wd.rank < b.rank) {
                    best_for_m = Some(wd);
                }
            }
        }

        if let Some(wd) = best_for_m {
            cands.push(wd);
        }
    }

    cands.sort_by(|a, b| a.rank.partial_cmp(&b.rank).unwrap_or(std::cmp::Ordering::Equal));
    cands.truncate(max_donors);
    cands
}

fn partition_arbitrary_angles(
    squares: &[Square],
    free_mask: &[bool],
) -> (Vec<Square>, Vec<Square>, Vec<Square>, Vec<Square>) {
    let n = squares.len();
    let mut is_bnd = vec![false; n];
    for i in 0..n {
        if free_mask[i] {
            continue;
        }
        let a = squares[i];
        if (0..n).any(|j| free_mask[j] && (a.x - squares[j].x).hypot(a.y - squares[j].y) < 1.85) {
            is_bnd[i] = true;
        }
    }
    let mut is_guard = vec![false; n];
    for i in 0..n {
        if free_mask[i] || is_bnd[i] {
            continue;
        }
        let a = squares[i];
        if (0..n).any(|j| is_bnd[j] && (a.x - squares[j].x).hypot(a.y - squares[j].y) < 1.55) {
            is_guard[i] = true;
        }
    }
    let mut free = Vec::new();
    let mut bnd = Vec::new();
    let mut guard = Vec::new();
    let mut deep = Vec::new();
    for i in 0..n {
        if free_mask[i] {
            free.push(squares[i]);
        } else if is_bnd[i] {
            bnd.push(squares[i]);
        } else if is_guard[i] {
            guard.push(squares[i]);
        } else {
            deep.push(squares[i]);
        }
    }
    (free, bnd, guard, deep)
}

fn build_one_window_cavity(
    mut squares: Vec<Square>,
    must_free: &[bool],
    anchor_pts: &[(f64, f64)],
    init_radius: f64,
    extra_mask: &[bool],
    l_tgt: f64,
    tag_id: u32,
) -> Option<CavityRecord> {
    let n = squares.len();
    // Clamp all must_free squares strictly inside [0, l_tgt]^2
    for i in 0..n {
        if must_free[i] {
            let r = 0.5 * (squares[i].angle.cos().abs() + squares[i].angle.sin().abs());
            let hi = (l_tgt - r).max(r);
            squares[i].x = squares[i].x.clamp(r, hi);
            squares[i].y = squares[i].y.clamp(r, hi);
        }
    }

    let mut rad = init_radius;
    let mut use_extra = extra_mask.iter().any(|&b| b);
    let mut free_mask = vec![false; n];
    loop {
        for i in 0..n {
            let mut fm = must_free[i];
            if !fm && use_extra && extra_mask[i] {
                fm = true;
            }
            if !fm && rad > 0.0 {
                let s = squares[i];
                fm = anchor_pts
                    .iter()
                    .any(|&(ax, ay)| (s.x - ax).hypot(s.y - ay) <= rad);
            }
            free_mask[i] = fm;
        }
        let (free, bnd, guard, deep) = partition_arbitrary_angles(&squares, &free_mask);
        let m = free.len() + bnd.len() + guard.len();
        if m <= MAX_CAV_M {
            let mut ordered = Vec::with_capacity(n);
            ordered.extend_from_slice(&free);
            ordered.extend_from_slice(&bnd);
            ordered.extend_from_slice(&guard);
            ordered.extend_from_slice(&deep);
            if free.is_empty() {
                return None;
            }
            return Some(CavityRecord {
                n_free: free.len(),
                n_bnd: bnd.len(),
                n_guard: guard.len(),
                n_deep: deep.len(),
                l_tgt: l_tgt as f32,
                tag_id,
                squares: ordered,
            });
        }
        if use_extra && rad <= 4.0 {
            use_extra = false;
            continue;
        }
        if rad <= 0.7 {
            // Hard fallback: free ONLY must_free squares (guaranteed tiny)
            if use_extra {
                use_extra = false;
                rad = 0.0;
                continue;
            }
            let (free, bnd, guard, deep) = partition_arbitrary_angles(&squares, must_free);
            let m2 = free.len() + bnd.len() + guard.len();
            if m2 <= MAX_CAV_M && !free.is_empty() {
                let mut ordered = Vec::with_capacity(n);
                ordered.extend_from_slice(&free);
                ordered.extend_from_slice(&bnd);
                ordered.extend_from_slice(&guard);
                ordered.extend_from_slice(&deep);
                return Some(CavityRecord {
                    n_free: free.len(),
                    n_bnd: bnd.len(),
                    n_guard: guard.len(),
                    n_deep: deep.len(),
                    l_tgt: l_tgt as f32,
                    tag_id,
                    squares: ordered,
                });
            }
            return None;
        }
        rad = (rad - 0.7).max(0.0);
    }
}

pub fn generate_window_cavities(
    store: &[Option<(Packing, f64)>],
    n: usize,
    cur_l: f64,
    pub_l: f64,
    num_cavities: usize,
) -> (Vec<CavityRecord>, Vec<(usize, usize, f64, usize, f64)>) {
    let donors = find_window_donors(store, n, cur_l, 4);
    let summary: Vec<(usize, usize, f64, usize, f64)> = donors
        .iter()
        .map(|d| (d.donor_m, d.dk, d.l_new, d.deficit, d.worst_prot))
        .collect();
    let mut cavs: Vec<CavityRecord> = Vec::with_capacity(num_cavities);

    for (di, d) in donors.iter().enumerate() {
        let l_tight = d.l_new.max(pub_l).min(cur_l - 0.0005);
        let l_slack = (0.45 * l_tight + 0.55 * (cur_l - 0.0004))
            .max(l_tight + 0.0005)
            .min(cur_l - 0.0003);
        let l_list = [l_tight, l_slack];

        for (li, &lt) in l_list.iter().enumerate() {
            let sx = if d.ox > 0.0 { (lt - d.l_new).max(0.0) } else { 0.0 };
            let sy = if d.oy > 0.0 { (lt - d.l_new).max(0.0) } else { 0.0 };

            let mut base_sq: Vec<Square> = Vec::with_capacity(n);
            let mut prots: Vec<f64> = Vec::with_capacity(n);
            for i in 0..n {
                let (s, p) = d.sorted_sq[i];
                base_sq.push(Square {
                    x: s.x + sx,
                    y: s.y + sy,
                    angle: s.angle,
                });
                prots.push(p);
            }

            let mut prot_idx: Vec<usize> = (0..n).filter(|&i| prots[i] > 1e-4).collect();
            if prot_idx.is_empty() {
                // Fallback: 2 squares closest to the cut wall(s)
                let mut dist_idx: Vec<(f64, usize)> = (0..n)
                    .map(|i| {
                        let s = base_sq[i];
                        let dw = s.x.min(lt - s.x).min(s.y).min(lt - s.y);
                        (dw, i)
                    })
                    .collect();
                dist_idx.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
                prot_idx = dist_idx.iter().take(2).map(|x| x.1).collect();
            }

            let mut must_free = vec![false; n];
            let mut anchors: Vec<(f64, f64)> = Vec::with_capacity(prot_idx.len());
            for &pi in &prot_idx {
                must_free[pi] = true;
                anchors.push((base_sq[pi].x, base_sq[pi].y));
            }
            let empty_extra = vec![false; n];

            // Mode 0 (tag 600+): Extra-Wide End-Cap Melt R=12.5 (dynamically shrunk to fit M<=640)
            let base_tag = (di * 10 + li) as u32;
            if let Some(c) = build_one_window_cavity(
                base_sq.clone(),
                &must_free,
                &anchors,
                12.5,
                &empty_extra,
                lt,
                600 + base_tag,
            ) {
                cavs.push(c);
            }

            // Mode 1 (tag 700+): Wide End-Cap Melt R=8.5
            if let Some(c) = build_one_window_cavity(
                base_sq.clone(),
                &must_free,
                &anchors,
                8.5,
                &empty_extra,
                lt,
                700 + base_tag,
            ) {
                cavs.push(c);
            }

            // Mode 2 (tag 800+): Full Touching Tilted-Band Melt
            let mut band_extra = vec![false; n];
            let anchor_signs: Vec<f64> = prot_idx
                .iter()
                .map(|&pi| wrap_pi4(base_sq[pi].angle))
                .filter(|a| a.abs() >= 2.0_f64.to_radians())
                .collect();
            for i in 0..n {
                let ang = wrap_pi4(base_sq[i].angle);
                if ang.abs() < 2.0_f64.to_radians() {
                    continue;
                }
                let near_any = anchors
                    .iter()
                    .any(|&(ax, ay)| (base_sq[i].x - ax).hypot(base_sq[i].y - ay) < 10.0);
                let same_sign = anchor_signs.is_empty()
                    || anchor_signs.iter().any(|&asg| asg.signum() == ang.signum());
                if near_any && same_sign {
                    band_extra[i] = true;
                }
            }
            if let Some(c) = build_one_window_cavity(
                base_sq.clone(),
                &must_free,
                &anchors,
                4.0,
                &band_extra,
                lt,
                800 + base_tag,
            ) {
                cavs.push(c);
            }

            // Mode 3 (tag 900+): Drop up to 4 worst protruding squares + farthest-point void insert
            let mut drop_indices: Vec<usize> = prot_idx.clone();
            drop_indices.sort_by(|&a, &b| prots[b].partial_cmp(&prots[a]).unwrap_or(std::cmp::Ordering::Equal));
            drop_indices.truncate(4);
            let mut drop_flag = vec![false; n];
            for &di2 in &drop_indices {
                drop_flag[di2] = true;
            }
            let mut m3_sq: Vec<Square> = Vec::with_capacity(n);
            let mut m3_must: Vec<bool> = Vec::with_capacity(n);
            for i in 0..n {
                if !drop_flag[i] {
                    m3_sq.push(base_sq[i]);
                    m3_must.push(must_free[i]);
                }
            }
            let need_ins = n - m3_sq.len();
            let mut m3_anchors = anchors.clone();
            let tilted_pts: Vec<(f64, f64)> = m3_sq
                .iter()
                .filter(|s| wrap_pi4(s.angle).abs() >= 2.0_f64.to_radians())
                .map(|s| (s.x, s.y))
                .collect();
            let step = 0.45;
            let ng = ((lt - 1.1) / step).max(2.0).ceil() as usize;
            for _ in 0..need_ins {
                let mut best_sc = -1.0f64;
                let mut best_xy = (0.5 * lt, 0.5 * lt);
                for iy in 0..=ng {
                    let y = 0.55 + (iy as f64 / ng as f64) * (lt - 1.1).max(0.0);
                    for ix in 0..=ng {
                        let x = 0.55 + (ix as f64 / ng as f64) * (lt - 1.1).max(0.0);
                        let d2 = m3_sq
                            .iter()
                            .map(|s| (s.x - x) * (s.x - x) + (s.y - y) * (s.y - y))
                            .fold(f64::INFINITY, f64::min);
                        let near_tlt = tilted_pts
                            .iter()
                            .any(|&(tx, ty)| (tx - x) * (tx - x) + (ty - y) * (ty - y) <= 16.0);
                        let sc = d2 * if near_tlt { 1.15 } else { 1.0 };
                        if sc > best_sc {
                            best_sc = sc;
                            best_xy = (x, y);
                        }
                    }
                }
                m3_sq.push(Square {
                    x: best_xy.0,
                    y: best_xy.1,
                    angle: 0.0,
                });
                m3_must.push(true);
                m3_anchors.push(best_xy);
            }
            if let Some(c) = build_one_window_cavity(
                m3_sq,
                &m3_must,
                &m3_anchors,
                6.5,
                &vec![false; n],
                lt,
                900 + base_tag,
            ) {
                cavs.push(c);
            }
        }
    }

    cavs.truncate(num_cavities);
    (cavs, summary)
}

pub fn run_window_cavities(
    store_dir: &Path,
    pub_best_path: &Path,
    n: usize,
    num_cavities: usize,
    out_bin: &Path,
) -> Result<(), String> {
    let store = load_all_store(store_dir);
    let pub_best = load_pub_best(pub_best_path)?;
    let (_, cur_l) = store
        .get(n)
        .and_then(|o| o.as_ref())
        .ok_or_else(|| format!("n={} not found in store {}", n, store_dir.display()))?;
    let pub_l = pub_best
        .get(n - 1)
        .copied()
        .filter(|x| x.is_finite())
        .unwrap_or(*cur_l);

    let (cavs, donors) = generate_window_cavities(&store, n, *cur_l, pub_l, num_cavities);
    if cavs.is_empty() {
        return Err(format!("generated 0 window cavities for n={}", n));
    }
    write_cavf_file(out_bin, n, pub_l.min(*cur_l), &cavs)?;

    let max_m = cavs
        .iter()
        .map(|c| c.n_free + c.n_bnd + c.n_guard)
        .max()
        .unwrap_or(0);
    let min_f = cavs.iter().map(|c| c.n_free).min().unwrap_or(0);
    let max_f = cavs.iter().map(|c| c.n_free).max().unwrap_or(0);
    let dstr: Vec<String> = donors
        .iter()
        .map(|(m, dk, ln, def, wp)| format!("{}->{}(dk={},L={:.5},def={},p={:.3})", m, n, dk, ln, def, wp))
        .collect();
    println!(
        "[win-cav] n={:4} cavs={} free=[{}..{}] max_M={} cur={:.6} pub={:.6} donors=[{}] -> {}",
        n,
        cavs.len(),
        min_f,
        max_f,
        max_m,
        cur_l,
        pub_l,
        dstr.join(", "),
        out_bin.display()
    );
    Ok(())
}

fn canonicalize_to_origin(p: &Packing) -> Vec<Square> {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    for s in &p.squares {
        let (sa, ca) = s.angle.sin_cos();
        let r = 0.5 * (ca.abs() + sa.abs());
        min_x = min_x.min(s.x - r);
        min_y = min_y.min(s.y - r);
    }
    p.squares
        .iter()
        .map(|s| Square {
            x: s.x - min_x,
            y: s.y - min_y,
            angle: normalize_angle(s.angle),
        })
        .collect()
}

fn median_angle(mut angles: Vec<f64>) -> f64 {
    if angles.is_empty() {
        return 0.0;
    }
    angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    angles[angles.len() / 2]
}

fn find_top_voids_in_box(
    squares: &[Square],
    l_box: f64,
    k_voids: usize,
    min_sep: f64,
    require_near_tilted: Option<f64>,
) -> Vec<(f64, f64, f64)> {
    let step = 0.35;
    let hi = (l_box - 0.55).max(0.55);
    let mut cands: Vec<(f64, f64, f64, f64)> = Vec::new();
    let mut gy = 0.55;
    while gy <= hi + 1e-9 {
        let mut gx = 0.55;
        while gx <= hi + 1e-9 {
            let mut d_min = f64::INFINITY;
            let mut near_tilt = false;
            let mut tilt_angles = Vec::new();
            for s in squares {
                let d = (s.x - gx).hypot(s.y - gy);
                if d < d_min {
                    d_min = d;
                }
                let wa = wrap_pi4(s.angle);
                if wa.abs() > 0.025 {
                    if d < 2.2 {
                        near_tilt = true;
                    }
                    if d < 2.6 {
                        tilt_angles.push(wa);
                    }
                }
            }
            if let Some(req_d) = require_near_tilted {
                let ok_t = squares
                    .iter()
                    .any(|s| wrap_pi4(s.angle).abs() > 0.025 && (s.x - gx).hypot(s.y - gy) <= req_d);
                if !ok_t {
                    gx += step;
                    continue;
                }
            }
            let sc = d_min + if near_tilt { 0.15 } else { 0.0 };
            let loc_ang = median_angle(tilt_angles);
            cands.push((sc, gx, gy, loc_ang));
            gx += step;
        }
        gy += step;
    }
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut picked: Vec<(f64, f64, f64)> = Vec::with_capacity(k_voids);
    for (_, x, y, ang) in cands {
        if picked.iter().all(|&(px, py, _)| (px - x).hypot(py - y) >= min_sep) {
            picked.push((x, y, ang));
            if picked.len() >= k_voids {
                break;
            }
        }
    }
    picked
}

fn pack_rfom_cavity(
    squares: Vec<Square>,
    mut free_mask: Vec<bool>,
    anchor: (f64, f64),
    l_tgt: f64,
    tag_id: u32,
) -> Option<CavityRecord> {
    let n = squares.len();
    if free_mask.len() != n {
        return None;
    }
    let build_rings = |fmask: &[bool]| -> (Vec<bool>, Vec<bool>, usize) {
        let mut is_bnd = vec![false; n];
        let mut nf = 0usize;
        for i in 0..n {
            if fmask[i] {
                nf += 1;
                continue;
            }
            let a = squares[i];
            if (0..n).any(|j| fmask[j] && (a.x - squares[j].x).hypot(a.y - squares[j].y) < 1.85) {
                is_bnd[i] = true;
            }
        }
        let mut is_guard = vec![false; n];
        let mut nb = 0usize;
        let mut ng = 0usize;
        for i in 0..n {
            if is_bnd[i] {
                nb += 1;
                continue;
            }
            if fmask[i] {
                continue;
            }
            let a = squares[i];
            if (0..n).any(|j| is_bnd[j] && (a.x - squares[j].x).hypot(a.y - squares[j].y) < 1.55) {
                is_guard[i] = true;
                ng += 1;
            }
        }
        (is_bnd, is_guard, nf + nb + ng)
    };

    // Keep free set bounded so free + bnd + guard fits inside MAX_CAV_M
    let cap_free = MAX_CAV_M.saturating_sub(100);
    let mut free_idxs: Vec<usize> = (0..n).filter(|&i| free_mask[i]).collect();
    if free_idxs.len() > cap_free {
        free_idxs.sort_by(|&a, &b| {
            let da = (squares[a].x - anchor.0).hypot(squares[a].y - anchor.1);
            let db = (squares[b].x - anchor.0).hypot(squares[b].y - anchor.1);
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
        free_mask.fill(false);
        for &i in &free_idxs[..cap_free] {
            free_mask[i] = true;
        }
        free_idxs.truncate(cap_free);
    }

    // Order free squares farthest-first from anchor for iterative trimming if M > MAX_CAV_M
    let mut trim_order: Vec<usize> = (0..n).filter(|&i| free_mask[i]).collect();
    trim_order.sort_by(|&a, &b| {
        let da = (squares[a].x - anchor.0).hypot(squares[a].y - anchor.1);
        let db = (squares[b].x - anchor.0).hypot(squares[b].y - anchor.1);
        db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut trim_pos = 0usize;
    let (is_bnd, is_guard) = loop {
        let (ib, ig, m) = build_rings(&free_mask);
        if m <= MAX_CAV_M {
            break (ib, ig);
        }
        let step = ((m - MAX_CAV_M).max(8)).min(24);
        let mut dropped = 0usize;
        while trim_pos < trim_order.len() && dropped < step {
            let idx = trim_order[trim_pos];
            trim_pos += 1;
            if free_mask[idx] {
                free_mask[idx] = false;
                dropped += 1;
            }
        }
        if dropped == 0 {
            return None;
        }
    };

    let mut free = Vec::new();
    let mut bnd = Vec::new();
    let mut guard = Vec::new();
    let mut deep = Vec::new();
    for i in 0..n {
        let mut s = squares[i];
        if free_mask[i] {
            let (sa, ca) = s.angle.sin_cos();
            let r = 0.5 * (ca.abs() + sa.abs());
            let hi = (l_tgt - r).max(r);
            s.x = s.x.clamp(r, hi);
            s.y = s.y.clamp(r, hi);
            free.push(s);
        } else if is_bnd[i] {
            bnd.push(s);
        } else if is_guard[i] {
            guard.push(s);
        } else {
            deep.push(s);
        }
    }
    if free.is_empty() || free.len() + bnd.len() + guard.len() > MAX_CAV_M {
        return None;
    }
    let mut ordered = Vec::with_capacity(n);
    ordered.extend_from_slice(&free);
    ordered.extend_from_slice(&bnd);
    ordered.extend_from_slice(&guard);
    ordered.extend_from_slice(&deep);
    Some(CavityRecord {
        n_free: free.len(),
        n_bnd: bnd.len(),
        n_guard: guard.len(),
        n_deep: deep.len(),
        l_tgt: l_tgt as f32,
        tag_id,
        squares: ordered,
    })
}

pub fn generate_rfom_cavities(
    store: &[Option<(Packing, f64)>],
    n: usize,
    cur_l: f64,
    pub_l: f64,
    num_cavities: usize,
) -> (Vec<CavityRecord>, f64, f64) {
    let Some((cur_pack, _)) = store.get(n).and_then(|o| o.as_ref()) else {
        return (Vec::new(), f64::NAN, 0.0);
    };
    let Some((prev_pack, prev_l)) = store.get(n - 1).and_then(|o| o.as_ref()) else {
        return (Vec::new(), f64::NAN, 0.0);
    };
    let prev_l = *prev_l;
    let d_area = cur_l * cur_l - prev_l * prev_l;
    let l_tgt = cur_l - 0.0004;
    let l_tgt_deep = if cur_l - pub_l > 0.004 {
        0.5 * (cur_l + pub_l)
    } else {
        cur_l - 0.002
    };

    let mut cavs: Vec<CavityRecord> = Vec::with_capacity(num_cavities + 4);
    let prev_orig = canonicalize_to_origin(prev_pack);

    // Helper for radial free mask around one or two points
    let radial_mask = |sq: &[Square], pts: &[(f64, f64)], rad: f64| -> Vec<bool> {
        sq.iter()
            .map(|s| pts.iter().any(|&(px, py)| (s.x - px).hypot(s.y - py) <= rad))
            .collect()
    };

    // Family 1 (tag 100..105): n-1 -> n Scaled Void Insertion + Mega-Radial Melt
    let scale_prev = |lt: f64| -> Vec<Square> {
        let sc = (lt / prev_l.max(1e-6)).max(1.0);
        prev_orig
            .iter()
            .map(|s| {
                let (sa, ca) = s.angle.sin_cos();
                let r = 0.5 * (ca.abs() + sa.abs());
                let hi = (lt - r).max(r);
                Square {
                    x: (s.x * sc).clamp(r, hi),
                    y: (s.y * sc).clamp(r, hi),
                    angle: s.angle,
                }
            })
            .collect()
    };
    let scaled_1 = scale_prev(l_tgt);
    let voids_1 = find_top_voids_in_box(&scaled_1, l_tgt, 4, 3.0, None);
    for (vi, &(vx, vy, loc_ang)) in voids_1.iter().enumerate() {
        if vi == 0 {
            let mut sq = scaled_1.clone();
            sq.push(Square { x: vx, y: vy, angle: loc_ang });
            let fm = radial_mask(&sq, &[(vx, vy)], 13.5);
            if let Some(c) = pack_rfom_cavity(sq, fm, (vx, vy), l_tgt, 100) {
                cavs.push(c);
            }
            let mut sq0 = scaled_1.clone();
            sq0.push(Square { x: vx, y: vy, angle: 0.0 });
            let fm0 = radial_mask(&sq0, &[(vx, vy)], 9.5);
            if let Some(c) = pack_rfom_cavity(sq0, fm0, (vx, vy), l_tgt, 101) {
                cavs.push(c);
            }
            let mut sqd = scale_prev(l_tgt_deep);
            let scd = l_tgt_deep / l_tgt;
            let (vxd, vyd) = (vx * scd, vy * scd);
            sqd.push(Square { x: vxd, y: vyd, angle: loc_ang });
            let fmd = radial_mask(&sqd, &[(vxd, vyd)], 13.5);
            if let Some(c) = pack_rfom_cavity(sqd, fmd, (vxd, vyd), l_tgt_deep, 102) {
                cavs.push(c);
            }
        } else if vi == 1 {
            let mut sq = scaled_1.clone();
            sq.push(Square { x: vx, y: vy, angle: loc_ang });
            let fm = radial_mask(&sq, &[(vx, vy)], 13.5);
            if let Some(c) = pack_rfom_cavity(sq, fm, (vx, vy), l_tgt, 103) {
                cavs.push(c);
            }
        } else {
            let mut sq = scaled_1.clone();
            sq.push(Square { x: vx, y: vy, angle: loc_ang });
            let fm = radial_mask(&sq, &[(vx, vy)], 10.5);
            if let Some(c) = pack_rfom_cavity(sq, fm, (vx, vy), l_tgt, 102 + vi as u32) {
                cavs.push(c);
            }
        }
    }

    // Family 2 (tag 200..202): n-1 -> n Whole-Tilted-Band + Concentrated Slack Melt
    let tilted_idx: Vec<usize> = (0..prev_orig.len())
        .filter(|&i| wrap_pi4(prev_orig[i].angle).abs() > 0.025)
        .collect();
    let band_ang = median_angle(tilted_idx.iter().map(|&i| wrap_pi4(prev_orig[i].angle)).collect());
    if !tilted_idx.is_empty() {
        let tx = tilted_idx.iter().map(|&i| prev_orig[i].x).sum::<f64>() / tilted_idx.len() as f64;
        let ty = tilted_idx.iter().map(|&i| prev_orig[i].y).sum::<f64>() / tilted_idx.len() as f64;
        let build_shifted = |lt: f64| -> (Vec<Square>, Vec<bool>) {
            let dl = (lt - prev_l).max(0.0);
            let sq: Vec<Square> = prev_orig
                .iter()
                .map(|s| {
                    let is_t = wrap_pi4(s.angle).abs() > 0.025;
                    let nx = if !is_t && s.x > tx { s.x + dl } else { s.x };
                    let ny = if !is_t && s.y > ty { s.y + dl } else { s.y };
                    Square { x: nx, y: ny, angle: s.angle }
                })
                .collect();
            let mut fm = vec![false; sq.len()];
            for i in 0..sq.len() {
                if wrap_pi4(sq[i].angle).abs() > 0.025 {
                    fm[i] = true;
                }
            }
            for i in 0..sq.len() {
                if fm[i] {
                    continue;
                }
                let a = sq[i];
                if tilted_idx.iter().any(|&ti| (a.x - sq[ti].x).hypot(a.y - sq[ti].y) <= 2.0) {
                    fm[i] = true;
                }
            }
            (sq, fm)
        };
        let (base_sh, base_fm) = build_shifted(l_tgt);
        let voids_t = find_top_voids_in_box(&base_sh, l_tgt, 2, 2.8, Some(2.5));
        for (vi, &(vx, vy, _)) in voids_t.iter().enumerate() {
            let mut sq = base_sh.clone();
            let mut fm = base_fm.clone();
            sq.push(Square { x: vx, y: vy, angle: band_ang });
            fm.push(true);
            if let Some(c) = pack_rfom_cavity(sq, fm, (vx, vy), l_tgt, 200 + vi as u32) {
                cavs.push(c);
            }
        }
        if let Some(&(vx, vy, _)) = voids_t.first() {
            let (mut sqd, mut fmd) = build_shifted(l_tgt_deep);
            sqd.push(Square { x: vx, y: vy, angle: band_ang });
            fmd.push(true);
            if let Some(c) = pack_rfom_cavity(sqd, fmd, (vx, vy), l_tgt_deep, 202) {
                cavs.push(c);
            }
        }
    }

    // Family 3 (tag 300..301): n-2 -> n Double-Void Insertion + Mega-Cavity Melt
    if n >= 3 {
        if let Some((prev2_pack, prev2_l)) = store.get(n - 2).and_then(|o| o.as_ref()) {
            let prev2_l = *prev2_l;
            if cur_l * cur_l - prev2_l * prev2_l >= 2.0 {
                let p2_orig = canonicalize_to_origin(prev2_pack);
                let sc2 = (l_tgt / prev2_l.max(1e-6)).max(1.0);
                let scaled_2: Vec<Square> = p2_orig
                    .iter()
                    .map(|s| {
                        let (sa, ca) = s.angle.sin_cos();
                        let r = 0.5 * (ca.abs() + sa.abs());
                        let hi = (l_tgt - r).max(r);
                        Square {
                            x: (s.x * sc2).clamp(r, hi),
                            y: (s.y * sc2).clamp(r, hi),
                            angle: s.angle,
                        }
                    })
                    .collect();
                let voids_2 = find_top_voids_in_box(&scaled_2, l_tgt, 2, 3.0, None);
                if voids_2.len() == 2 {
                    let (v0x, v0y, a0) = voids_2[0];
                    let (v1x, v1y, a1) = voids_2[1];
                    for (vi, &(ang0, ang1)) in [(a0, a1), (0.0, 0.0)].iter().enumerate() {
                        let mut sq = scaled_2.clone();
                        sq.push(Square { x: v0x, y: v0y, angle: ang0 });
                        sq.push(Square { x: v1x, y: v1y, angle: ang1 });
                        let fm = radial_mask(&sq, &[(v0x, v0y), (v1x, v1y)], 11.5);
                        let anchor = (0.5 * (v0x + v1x), 0.5 * (v0y + v1y));
                        if let Some(c) = pack_rfom_cavity(sq, fm, anchor, l_tgt, 300 + vi as u32) {
                            cavs.push(c);
                        }
                    }
                }
            }
        }
    }

    // Family 4 (tag 400..401): n -> n Cross-Orientation 6-Square Nucleation
    let cur_orig = canonicalize_to_origin(cur_pack);
    let cur_band = median_angle(
        cur_orig
            .iter()
            .filter_map(|s| {
                let w = wrap_pi4(s.angle);
                if w.abs() > 0.025 { Some(w) } else { None }
            })
            .collect(),
    );
    let nuc_ang = if cur_band.abs() > 0.05 { cur_band } else { 0.39 };
    if let Some(&(vx, vy, _)) = find_top_voids_in_box(&cur_orig, cur_l, 1, 2.5, Some(2.8)).first() {
        let scd = l_tgt_deep / cur_l.max(1e-6);
        for (vi, &sgn) in [1.0f64, -1.0f64].iter().enumerate() {
            let mut sq: Vec<Square> = cur_orig
                .iter()
                .map(|s| {
                    let (sa, ca) = s.angle.sin_cos();
                    let r = 0.5 * (ca.abs() + sa.abs());
                    let hi = (l_tgt_deep - r).max(r);
                    Square {
                        x: (s.x * scd).clamp(r, hi),
                        y: (s.y * scd).clamp(r, hi),
                        angle: s.angle,
                    }
                })
                .collect();
            let (vxd, vyd) = (vx * scd, vy * scd);
            let mut upr_near: Vec<(f64, usize)> = sq
                .iter()
                .enumerate()
                .filter(|(_, s)| wrap_pi4(s.angle).abs() <= 0.025)
                .map(|(i, s)| ((s.x - vxd).hypot(s.y - vyd), i))
                .collect();
            upr_near.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            for &(_, idx) in upr_near.iter().take(6) {
                sq[idx].angle = normalize_angle(sgn * nuc_ang);
            }
            let fm = radial_mask(&sq, &[(vxd, vyd)], 10.5);
            if let Some(c) = pack_rfom_cavity(sq, fm, (vxd, vyd), l_tgt_deep, 400 + vi as u32) {
                cavs.push(c);
            }
        }
    }

    cavs.truncate(num_cavities);
    (cavs, prev_l, d_area)
}

pub fn run_rfom_cavities(
    store_dir: &Path,
    pub_best_path: &Path,
    n: usize,
    num_cavities: usize,
    out_bin: &Path,
) -> Result<(), String> {
    let store = load_all_store(store_dir);
    let pub_best = load_pub_best(pub_best_path)?;
    let (_, cur_l) = store
        .get(n)
        .and_then(|o| o.as_ref())
        .ok_or_else(|| format!("n={} not found in store {}", n, store_dir.display()))?;
    let pub_l = pub_best
        .get(n - 1)
        .copied()
        .filter(|x| x.is_finite())
        .unwrap_or(*cur_l);

    let (cavs, prev_l, d_area) = generate_rfom_cavities(&store, n, *cur_l, pub_l, num_cavities);
    if cavs.is_empty() {
        return Err(format!("generated 0 RFOM cavities for n={}", n));
    }
    write_cavf_file(out_bin, n, (*cur_l - 0.0004).min(pub_l.max(*cur_l - 0.0004)), &cavs)?;

    let max_m = cavs
        .iter()
        .map(|c| c.n_free + c.n_bnd + c.n_guard)
        .max()
        .unwrap_or(0);
    let min_f = cavs.iter().map(|c| c.n_free).min().unwrap_or(0);
    let max_f = cavs.iter().map(|c| c.n_free).max().unwrap_or(0);
    let tags: Vec<u32> = cavs.iter().map(|c| c.tag_id).collect();
    println!(
        "[rfom-cav] n={:4} cavs={} cur={:.6} prev={:.6} dA={:+.2} free=[{}..{}] max_M={} tags={:?} -> {}",
        n,
        cavs.len(),
        cur_l,
        prev_l,
        d_area,
        min_f,
        max_f,
        max_m,
        tags,
        out_bin.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cavity_seeds_valid_and_zero_upright_overlap() {
        let store_dir = Path::new("../solutions/best");
        let pub_path = Path::new("../public_cache/jonathan1506/joegun-squares-packings/best.json");
        if !store_dir.exists() || !pub_path.exists() {
            return;
        }
        let store = load_all_store(store_dir);
        let pub_best = load_pub_best(pub_path).unwrap();

        for &n in &[229usize, 797usize] {
            let (p_cur, cur_l) = store[n].as_ref().unwrap();
            let pub_l = pub_best[n - 1];
            for &wipe_only in &[true, false] {
                let cavs = generate_cavities(p_cur, *cur_l, pub_l, 16, wipe_only, 42 + n as u64);
                assert!(!cavs.is_empty(), "empty cavities for n={} wipe={}", n, wipe_only);
                for c in &cavs {
                    assert_eq!(c.n_free + c.n_bnd + c.n_guard + c.n_deep, n);
                    assert_eq!(c.squares.len(), n);
                    if n == 229 && wipe_only {
                        assert_eq!(c.n_free, 63, "n=229 wipe_only must preserve all 166 upright squares (n_free=63), got {}", c.n_free);
                    }
                    let m = c.n_free + c.n_bnd + c.n_guard;
                    assert!(m <= MAX_CAV_M, "M={} > MAX_CAV_M", m);
                    let u_all = &c.squares[c.n_free..];
                    let ov = max_overlap(u_all, 0.0);
                    assert!(ov <= 1e-6, "upright overlap={} for n={} wipe={} tag={}", ov, n, wipe_only, c.tag_id);

                    let bnd = &c.squares[c.n_free..(c.n_free + c.n_bnd)];
                    let deep = &c.squares[m..];
                    for d in deep {
                        for b in bnd {
                            let dist = (d.x - b.x).hypot(d.y - b.y);
                            assert!(dist > 1.4, "deep square too close to bnd: {} (n={} tag={})", dist, n, c.tag_id);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_window_cavities_on_901_and_229() {
        let store_dir = Path::new("../solutions/best");
        let pub_path = Path::new("../public_cache/jonathan1506/joegun-squares-packings/best.json");
        if !store_dir.exists() || !pub_path.exists() {
            return;
        }
        let store = load_all_store(store_dir);
        let pub_best = load_pub_best(pub_path).unwrap();

        for &(n, exp_donor) in &[(901usize, 962usize), (229usize, 366usize)] {
            let (_, cur_l) = store[n].as_ref().unwrap();
            let pub_l = pub_best[n - 1];
            let (cavs, donors) = generate_window_cavities(&store, n, *cur_l, pub_l, 32);
            assert!(cavs.len() >= 8, "expected >=8 window cavities for n={}, got {}", n, cavs.len());
            assert!(
                donors.iter().any(|d| d.0 == exp_donor),
                "expected donor {} for n={}, got {:?}",
                exp_donor,
                n,
                donors
            );
            for c in &cavs {
                assert_eq!(c.n_free + c.n_bnd + c.n_guard + c.n_deep, n);
                assert_eq!(c.squares.len(), n);
                let m = c.n_free + c.n_bnd + c.n_guard;
                assert!(m <= MAX_CAV_M, "M={} > MAX_CAV_M for n={} tag={}", m, n, c.tag_id);
                let u_all = &c.squares[c.n_free..];
                let ov = max_overlap(u_all, 0.0);
                assert!(ov <= 1e-6, "fixed overlap={} for n={} tag={}", ov, n, c.tag_id);
            }
        }
    }

    #[test]
    fn test_rfom_cavities_on_685_and_229() {
        let store_dir = Path::new("../solutions/best");
        let pub_path = Path::new("../public_cache/jonathan1506/joegun-squares-packings/best.json");
        if !store_dir.exists() || !pub_path.exists() {
            return;
        }
        let store = load_all_store(store_dir);
        let pub_best = load_pub_best(pub_path).unwrap();

        for &n in &[685usize, 229usize] {
            let (_, cur_l) = store[n].as_ref().unwrap();
            let pub_l = pub_best[n - 1];
            let (cavs, _prev_l, _d_area) = generate_rfom_cavities(&store, n, *cur_l, pub_l, 12);
            assert!(cavs.len() >= 8, "expected >=8 RFOM cavities for n={}, got {}", n, cavs.len());
            for c in &cavs {
                assert_eq!(c.n_free + c.n_bnd + c.n_guard + c.n_deep, n);
                assert_eq!(c.squares.len(), n);
                let m = c.n_free + c.n_bnd + c.n_guard;
                assert!(m <= MAX_CAV_M, "M={} > MAX_CAV_M for n={} tag={}", m, n, c.tag_id);
                let lt = c.l_tgt as f64;
                for s in &c.squares {
                    assert!(s.x.is_finite() && s.y.is_finite() && s.angle.is_finite());
                }
                for s in &c.squares[..c.n_free] {
                    assert!(
                        s.x >= -1e-6 && s.x <= lt + 1e-6 && s.y >= -1e-6 && s.y <= lt + 1e-6,
                        "free square out of [0, {:.4}]: ({:.4}, {:.4})",
                        lt, s.x, s.y
                    );
                }
            }
        }
    }
}
