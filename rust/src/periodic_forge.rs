use crate::band_seeds::bipartite_mis;
use crate::cavity_forge::{write_cavf_file, CavityRecord, MAX_CAV_M};
use crate::closure::load_all_store;
use crate::geom::{max_overlap, sat_overlap_exact};
use crate::graft_milp::{milp_upright_refill, HighsMipCtx};
use crate::model::{normalize_angle, Square};
use crate::slp::HighsCtx;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Read;
use std::os::raw::c_int;
use std::path::Path;
use std::time::Instant;

pub const PSTR_MAGIC: u32 = 0x5053_5452;

#[inline]
fn floor_div_i(a: i32, b: i32) -> i32 {
    let mut q = a / b;
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) {
        q -= 1;
    }
    q
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PeriodicCrystal {
    pub px: i32,
    pub py: i32,
    pub w_int: usize,
    pub m: usize,
    pub dy_mode: u32,
    pub sr: usize,
    pub w_min: f64,
    pub f_min: f64,
    pub gain: i32,
    pub gain_per_row: f64,
    pub max_ov: f64,
    /// `[x, y, angle]` tuples of length `m`.
    pub squares: Vec<[f64; 3]>,
}

struct PstrCell {
    w: f64,
    sr: usize,
    ov: f32,
    squares: Vec<Square>,
}

struct PstrFile {
    px: i32,
    py: i32,
    w_int: usize,
    m: usize,
    dy_mode: u32,
    cells: Vec<PstrCell>,
}

fn load_pstr_bin(path: &Path) -> Result<PstrFile, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut hdr = [0u8; 28];
    f.read_exact(&mut hdr).map_err(|e| format!("read header: {}", e))?;
    let magic = u32::from_le_bytes(hdr[0..4].try_into().unwrap());
    if magic != PSTR_MAGIC {
        return Err(format!("bad PSTR magic: 0x{:08x}", magic));
    }
    let px = i32::from_le_bytes(hdr[4..8].try_into().unwrap());
    let py = i32::from_le_bytes(hdr[8..12].try_into().unwrap());
    let w_int = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
    let m = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
    let dy_mode = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
    let count = u32::from_le_bytes(hdr[24..28].try_into().unwrap()) as usize;

    let mut cells = Vec::with_capacity(count);
    for _ in 0..count {
        let mut ch = [0u8; 16];
        f.read_exact(&mut ch).map_err(|e| format!("read cell hdr: {}", e))?;
        let w = f64::from_le_bytes(ch[0..8].try_into().unwrap());
        let sr = u32::from_le_bytes(ch[8..12].try_into().unwrap()) as usize;
        let ov = f32::from_le_bytes(ch[12..16].try_into().unwrap());
        let mut buf = vec![0u8; m * 3 * 8];
        f.read_exact(&mut buf).map_err(|e| format!("read cell xyz: {}", e))?;
        let mut sq = Vec::with_capacity(m);
        for i in 0..m {
            let o = i * 24;
            let x = f64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
            let y = f64::from_le_bytes(buf[o + 8..o + 16].try_into().unwrap());
            let a = f64::from_le_bytes(buf[o + 16..o + 24].try_into().unwrap());
            sq.push(Square {
                x,
                y,
                angle: normalize_angle(a),
            });
        }
        cells.push(PstrCell { w, sr, ov, squares: sq });
    }

    Ok(PstrFile {
        px,
        py,
        w_int,
        m,
        dy_mode,
        cells,
    })
}

#[inline]
fn left_tooth(px: i32, py: i32, jr: i32, ox: f64, oy: f64) -> Square {
    Square {
        x: floor_div_i(jr * px, py) as f64 - 0.5 + ox,
        y: jr as f64 + 0.5 + oy,
        angle: 0.0,
    }
}

#[inline]
fn right_tooth(
    px: i32,
    py: i32,
    w_int: usize,
    dy_mode: u32,
    sr: usize,
    w_cur: f64,
    jr: i32,
    ox: f64,
    oy: f64,
) -> Square {
    let xr_base = floor_div_i((jr + sr as i32) * px, py);
    let dy_shift = if dy_mode != 0 {
        w_cur - w_int as f64
    } else {
        0.0
    };
    Square {
        x: w_cur + 0.5 + xr_base as f64 + ox,
        y: jr as f64 + 0.5 + dy_shift + oy,
        angle: 0.0,
    }
}

#[inline]
fn wrap_periodic(sq: &mut [Square], px: i32, py: i32) {
    let fpx = px as f64;
    let fpy = py as f64;
    for s in sq.iter_mut() {
        while s.y < 0.0 {
            s.y += fpy;
            s.x += fpx;
        }
        while s.y >= fpy {
            s.y -= fpy;
            s.x -= fpx;
        }
        s.angle = normalize_angle(s.angle);
    }
}

pub fn periodic_max_overlap(
    squares: &[Square],
    px: i32,
    py: i32,
    w_int: usize,
    dy_mode: u32,
    sr: usize,
    w_cur: f64,
    clearance: f64,
) -> f64 {
    let side = 1.0 + clearance;
    let k_max = if py == 1 { 2 } else { 1 };
    let m = squares.len();
    let mut mx = 0.0f64;

    for k in -k_max..=k_max {
        let ox = (k * px) as f64;
        let oy = (k * py) as f64;
        for i in 0..m {
            let a = squares[i];
            let j_start = if k == 0 { i + 1 } else { 0 };
            for j in j_start..m {
                if k == 0 && j == i {
                    continue;
                }
                let b = Square {
                    x: squares[j].x + ox,
                    y: squares[j].y + oy,
                    angle: squares[j].angle,
                };
                if (a.x - b.x).abs() < 1.48 && (a.y - b.y).abs() < 1.48 {
                    let ov = sat_overlap_exact(a, b, side);
                    if ov > mx {
                        mx = ov;
                    }
                }
            }
            for jr in 0..py {
                let lt = left_tooth(px, py, jr, ox, oy);
                if (a.x - lt.x).abs() < 1.48 && (a.y - lt.y).abs() < 1.48 {
                    let ov = sat_overlap_exact(a, lt, side);
                    if ov > mx {
                        mx = ov;
                    }
                }
                let rt = right_tooth(px, py, w_int, dy_mode, sr, w_cur, jr, ox, oy);
                if (a.x - rt.x).abs() < 1.48 && (a.y - rt.y).abs() < 1.48 {
                    let ov = sat_overlap_exact(a, rt, side);
                    if ov > mx {
                        mx = ov;
                    }
                }
            }
        }
    }
    mx
}

/// Exact periodic HiGHS Contact-LP (SLP) minimizing channel width `W` directly
/// using exact analytic kink-free vertex-against-edge linearization.
pub fn slp_periodic_compact(
    ctx: &mut HighsCtx,
    init_sq: &[Square],
    px: i32,
    py: i32,
    w_int: usize,
    dy_mode: u32,
    sr: usize,
    w_init: f64,
    clearance: f64,
    max_steps: usize,
) -> Option<(Vec<Square>, f64, f64)> {
    let m = init_sq.len();
    if m == 0 || py <= 0 {
        return None;
    }
    let side = 1.0 + clearance;
    let h_p = 0.5 * side;
    let k_max = if py == 1 { 2 } else { 1 };
    let dy_scale = if dy_mode != 0 { 1.0 } else { 0.0 };
    let u_rem = (w_int as i32) * py + (sr as i32) * px;
    let w_lb = w_int as f64 + ((m as i32 - u_rem) as f64 / py as f64).max(1e-4);
    ctx.set_time_limit(3.0);

    let mut sq = init_sq.to_vec();
    wrap_periodic(&mut sq, px, py);
    let mut w_cur = w_init;
    let mut cur_ov = periodic_max_overlap(&sq, px, py, w_int, dy_mode, sr, w_cur, clearance);
    let feas_tol = (0.5 * clearance).max(1e-9);
    let cert_clr = if clearance >= 2e-11 { 1e-11 } else { 0.0 };
    let mut delta = if cur_ov > 0.002 { 0.04 } else { 0.015 };

    // Variables: [dx_0..m, dy_0..m, dth_0..m, dW, s_ov]
    let n_col = 3 * m + 2;
    let col_dw = 3 * m;
    let col_s = 3 * m + 1;
    let mut col_cost = vec![0.0f64; n_col];
    col_cost[col_dw] = 1.0;
    col_cost[col_s] = 10000.0;

    let mut col_lo = vec![0.0f64; n_col];
    let mut col_hi = vec![0.0f64; n_col];
    let mut a_start: Vec<c_int> = Vec::with_capacity(2048);
    let mut a_index: Vec<c_int> = Vec::with_capacity(16384);
    let mut a_val: Vec<f64> = Vec::with_capacity(16384);
    let mut row_lo: Vec<f64> = Vec::with_capacity(2048);
    let mut row_hi: Vec<f64> = Vec::with_capacity(2048);

    let inf = 1e30;

    let push_pair_row =
        |a_idx: usize,
         b_idx_opt: Option<usize>,
         is_right_wall: bool,
         a: Square,
         b: Square,
         kink_tol: f64,
         a_start: &mut Vec<c_int>,
         a_index: &mut Vec<c_int>,
         a_val: &mut Vec<f64>,
         row_lo: &mut Vec<f64>,
         row_hi: &mut Vec<f64>| {
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            if dx.abs() >= 1.75 || dy.abs() >= 1.75 || dx * dx + dy * dy >= 2.75 * 2.75 {
                return;
            }
            let (sa, ca) = a.angle.sin_cos();
            let (sb, cb) = b.angle.sin_cos();
            let cdt = (cb * ca + sb * sa).abs();
            let sdt = (sb * ca - cb * sa).abs();
            let limit = h_p + h_p * (cdt + sdt);

            let p0 = dx * ca + dy * sa;
            let p1 = -dx * sa + dy * ca;
            let p2 = dx * cb + dy * sb;
            let p3 = -dx * sb + dy * cb;

            let gaps = [
                p0.abs() - limit,
                p1.abs() - limit,
                p2.abs() - limit,
                p3.abs() - limit,
            ];
            let mut k_best = 0usize;
            let mut g_best = gaps[0];
            for k in 1..4 {
                if gaps[k] > g_best {
                    g_best = gaps[k];
                    k_best = k;
                }
            }
            if g_best > 0.25 {
                return;
            }

            let (owner_is_a, nx, ny) = match k_best {
                0 => {
                    let sgn = if p0 >= 0.0 { 1.0 } else { -1.0 };
                    (true, sgn * ca, sgn * sa)
                }
                1 => {
                    let sgn = if p1 >= 0.0 { 1.0 } else { -1.0 };
                    (true, -sgn * sa, sgn * ca)
                }
                2 => {
                    let sgn = if p2 >= 0.0 { -1.0 } else { 1.0 };
                    (false, sgn * cb, sgn * sb)
                }
                _ => {
                    let sgn = if p3 >= 0.0 { -1.0 } else { 1.0 };
                    (false, -sgn * sb, sgn * cb)
                }
            };

            let (s_own, s_int) = if owner_is_a { (a, b) } else { (b, a) };
            let (s_i, c_i) = s_int.angle.sin_cos();
            let dx1 = h_p * (c_i - s_i);
            let dy1 = h_p * (s_i + c_i);
            let dx2 = h_p * (-c_i - s_i);
            let dy2 = h_p * (-s_i + c_i);
            let corners = [(dx1, dy1), (dx2, dy2), (-dx1, -dy1), (-dx2, -dy2)];

            let mut v_info = [(0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64); 4];
            for (ci, &(rx, ry)) in corners.iter().enumerate() {
                let wx = s_int.x + rx - s_own.x;
                let wy = s_int.y + ry - s_own.y;
                let gm = nx * wx + ny * wy - h_p;
                v_info[ci] = (gm, wx, wy, rx, ry);
            }
            v_info.sort_by(|u, v| u.0.partial_cmp(&v.0).unwrap_or(std::cmp::Ordering::Equal));

            let m_cnt = if v_info[1].0 - v_info[0].0 < kink_tol {
                2
            } else {
                1
            };
            let same_body = b_idx_opt == Some(a_idx);

            for &(gm, wx, wy, rx, ry) in &v_info[..m_cnt] {
                let at_own = -ny * wx + nx * wy;
                let at_int = -nx * ry + ny * rx;
                a_start.push(a_index.len() as c_int);
                match b_idx_opt {
                    Some(_) if same_body => {
                        let dth = at_own + at_int;
                        if dth.abs() > 1e-12 {
                            a_index.push((2 * m + a_idx) as c_int);
                            a_val.push(dth);
                        }
                    }
                    Some(bi) => {
                        let (own_i, int_i) = if owner_is_a { (a_idx, bi) } else { (bi, a_idx) };
                        a_index.push(own_i as c_int);
                        a_val.push(-nx);
                        a_index.push((m + own_i) as c_int);
                        a_val.push(-ny);
                        if at_own.abs() > 1e-12 {
                            a_index.push((2 * m + own_i) as c_int);
                            a_val.push(at_own);
                        }
                        a_index.push(int_i as c_int);
                        a_val.push(nx);
                        a_index.push((m + int_i) as c_int);
                        a_val.push(ny);
                        if at_int.abs() > 1e-12 {
                            a_index.push((2 * m + int_i) as c_int);
                            a_val.push(at_int);
                        }
                    }
                    None => {
                        if owner_is_a {
                            a_index.push(a_idx as c_int);
                            a_val.push(-nx);
                            a_index.push((m + a_idx) as c_int);
                            a_val.push(-ny);
                            if at_own.abs() > 1e-12 {
                                a_index.push((2 * m + a_idx) as c_int);
                                a_val.push(at_own);
                            }
                            if is_right_wall {
                                let dw = nx + dy_scale * ny;
                                if dw.abs() > 1e-12 {
                                    a_index.push(col_dw as c_int);
                                    a_val.push(dw);
                                }
                            }
                        } else {
                            a_index.push(a_idx as c_int);
                            a_val.push(nx);
                            a_index.push((m + a_idx) as c_int);
                            a_val.push(ny);
                            if at_int.abs() > 1e-12 {
                                a_index.push((2 * m + a_idx) as c_int);
                                a_val.push(at_int);
                            }
                            if is_right_wall {
                                let dw = -(nx + dy_scale * ny);
                                if dw.abs() > 1e-12 {
                                    a_index.push(col_dw as c_int);
                                    a_val.push(dw);
                                }
                            }
                        }
                    }
                }
                // Slack s_ov keeps LP feasible during untangling from positive overlap
                a_index.push(col_s as c_int);
                a_val.push(1.0);
                row_lo.push(-gm);
                row_hi.push(inf);
            }
        };

    for _step in 0..max_steps {
        for i in 0..m {
            col_lo[i] = -delta;
            col_hi[i] = delta;
            col_lo[m + i] = -delta;
            col_hi[m + i] = delta;
            col_lo[2 * m + i] = -delta * 1.5;
            col_hi[2 * m + i] = delta * 1.5;
        }
        let is_feas = cur_ov <= feas_tol;
        col_lo[col_dw] = -(delta.min(0.05));
        col_hi[col_dw] = if !is_feas { delta.max(0.08) } else { delta.min(0.02) };
        col_lo[col_s] = 0.0;
        col_hi[col_s] = if !is_feas { 1.0 } else { 0.0 };

        a_start.clear();
        a_index.clear();
        a_val.clear();
        row_lo.clear();
        row_hi.clear();

        let kink_tol = (0.05f64).max(2.0 * delta * 1.5);
        for k in -k_max..=k_max {
            let ox = (k * px) as f64;
            let oy = (k * py) as f64;
            for i in 0..m {
                let a = sq[i];
                let j_start = if k == 0 { i + 1 } else { 0 };
                for j in j_start..m {
                    if k == 0 && j == i {
                        continue;
                    }
                    // For k < 0 we already have symmetric pair (j, i, -k)
                    if k < 0 {
                        continue;
                    }
                    let b = Square {
                        x: sq[j].x + ox,
                        y: sq[j].y + oy,
                        angle: sq[j].angle,
                    };
                    push_pair_row(
                        i,
                        Some(j),
                        false,
                        a,
                        b,
                        kink_tol,
                        &mut a_start,
                        &mut a_index,
                        &mut a_val,
                        &mut row_lo,
                        &mut row_hi,
                    );
                }
                for jr in 0..py {
                    let lt = left_tooth(px, py, jr, ox, oy);
                    push_pair_row(
                        i,
                        None,
                        false,
                        a,
                        lt,
                        kink_tol,
                        &mut a_start,
                        &mut a_index,
                        &mut a_val,
                        &mut row_lo,
                        &mut row_hi,
                    );
                    let rt = right_tooth(px, py, w_int, dy_mode, sr, w_cur, jr, ox, oy);
                    push_pair_row(
                        i,
                        None,
                        true,
                        a,
                        rt,
                        kink_tol,
                        &mut a_start,
                        &mut a_index,
                        &mut a_val,
                        &mut row_lo,
                        &mut row_hi,
                    );
                }
            }
        }

        if row_lo.is_empty() {
            break;
        }
        let Some((sol, _)) = ctx.solve_rowwise(
            n_col,
            row_lo.len(),
            &col_cost,
            &col_lo,
            &col_hi,
            &row_lo,
            &row_hi,
            &a_start,
            &a_index,
            &a_val,
        ) else {
            delta *= 0.5;
            if delta < 1e-10 {
                break;
            }
            continue;
        };

        let mut accepted = false;
        let mut frac = 1.0f64;
        for _ls in 0..8 {
            let mut cand = sq.clone();
            for i in 0..m {
                cand[i].x += frac * sol[i];
                cand[i].y += frac * sol[m + i];
                cand[i].angle += frac * sol[2 * m + i];
            }
            wrap_periodic(&mut cand, px, py);
            let w_try = (w_cur + frac * sol[col_dw]).max(w_lb);
            let ov_try = periodic_max_overlap(&cand, px, py, w_int, dy_mode, sr, w_try, clearance);
            let better = if cur_ov > feas_tol {
                ov_try < cur_ov - 1e-10
            } else {
                ov_try <= feas_tol && w_try < w_cur - 1e-10
            };
            if better {
                let dw_imp = w_cur - w_try;
                let ov_imp = cur_ov - ov_try;
                sq = cand;
                w_cur = w_try;
                cur_ov = ov_try;
                accepted = true;
                if ov_imp > 1e-6 || dw_imp > 0.35 * delta {
                    delta = (delta * 1.25).min(0.05);
                }
                if cur_ov <= feas_tol && dw_imp < 1e-10 && delta < 1e-8 {
                    let ov_cert = periodic_max_overlap(&sq, px, py, w_int, dy_mode, sr, w_cur, cert_clr);
                    if ov_cert <= 0.0 {
                        return Some((sq, w_cur, ov_cert));
                    }
                }
                break;
            }
            frac *= 0.5;
        }
        if !accepted {
            delta *= 0.5;
            if delta < 1e-10 {
                break;
            }
        }
    }

    let ov_cert = periodic_max_overlap(&sq, px, py, w_int, dy_mode, sr, w_cur, cert_clr);
    if ov_cert <= 0.0 {
        Some((sq, w_cur, ov_cert))
    } else {
        None
    }
}

pub fn run_periodic_compact(
    in_bin: &Path,
    out_json: &Path,
    threads: usize,
) -> Result<(), String> {
    let t0 = Instant::now();
    let pstr = load_pstr_bin(in_bin)?;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon build: {}", e))?;

    let results: Vec<PeriodicCrystal> = pool.install(|| {
        pstr.cells
            .par_iter()
            .map_init(
                HighsCtx::new,
                |ctx, cell| {
                    let (sq_opt, w_min, ov) = slp_periodic_compact(
                        ctx,
                        &cell.squares,
                        pstr.px,
                        pstr.py,
                        pstr.w_int,
                        pstr.dy_mode,
                        cell.sr,
                        cell.w,
                        2e-8,
                        120,
                    )?;
                    // Strict double-check at exact 0.0 clearance as well
                    let ov0 = periodic_max_overlap(
                        &sq_opt,
                        pstr.px,
                        pstr.py,
                        pstr.w_int,
                        pstr.dy_mode,
                        cell.sr,
                        w_min,
                        0.0,
                    );
                    if ov0 > 0.0 || ov > 0.0 {
                        return None;
                    }
                    let u_rem = (pstr.w_int as i32) * pstr.py + (cell.sr as i32) * pstr.px;
                    let gain = pstr.m as i32 - u_rem;
                    Some(PeriodicCrystal {
                        px: pstr.px,
                        py: pstr.py,
                        w_int: pstr.w_int,
                        m: pstr.m,
                        dy_mode: pstr.dy_mode,
                        sr: cell.sr,
                        w_min,
                        f_min: w_min - pstr.w_int as f64,
                        gain,
                        gain_per_row: gain as f64 / pstr.py as f64,
                        max_ov: ov0,
                        squares: sq_opt.into_iter().map(|s| [s.x, s.y, s.angle]).collect(),
                    })
                },
            )
            .filter_map(|x| x)
            .collect()
    });

    let mut sorted = results;
    sorted.sort_by(|a, b| a.w_min.partial_cmp(&b.w_min).unwrap_or(std::cmp::Ordering::Equal));
    // Deduplicate identical (sr, w_min within 1e-6)
    let mut kept: Vec<PeriodicCrystal> = Vec::new();
    for c in sorted {
        if !kept.iter().any(|k| k.sr == c.sr && (k.w_min - c.w_min).abs() < 1e-6) {
            kept.push(c);
        }
        if kept.len() >= 12 {
            break;
        }
    }

    let js = serde_json::to_string(&kept).map_err(|e| format!("json ser: {}", e))?;
    if let Some(parent) = out_json.parent() {
        fs::create_dir_all(parent).ok();
    }
    fs::write(out_json, js).map_err(|e| format!("write {}: {}", out_json.display(), e))?;

    if let Some(best) = kept.first() {
        println!(
            "[pstr-lp] P=({:2},{}) w={:2} m={:2} dy={} | in={} cert={} | best_W={:.6} (f={:.6}, g={}, g/row={:.3}, sr={}) ov={:.1e} | {:.2}s",
            pstr.px, pstr.py, pstr.w_int, pstr.m, pstr.dy_mode,
            pstr.cells.len(), kept.len(), best.w_min, best.f_min, best.gain, best.gain_per_row, best.sr, best.max_ov,
            t0.elapsed().as_secs_f64()
        );
    } else {
        let min_in_ov = pstr.cells.iter().map(|c| c.ov).fold(f32::INFINITY, f32::min);
        println!(
            "[pstr-lp] P=({:2},{}) w={:2} m={:2} dy={} | in={} cert=0 (min_in_ov={:.5}) | {:.2}s",
            pstr.px, pstr.py, pstr.w_int, pstr.m, pstr.dy_mode,
            pstr.cells.len(), min_in_ov, t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn tile_crystal_into_box(
    cry: &PeriodicCrystal,
    l_tgt: f64,
    x_shift: f64,
    transpose: bool,
    clip_plane: Option<(f64, f64, f64)>,
) -> Vec<Square> {
    let fpx = cry.px as f64;
    let fpy = cry.py as f64;
    let k_lo = -2i32;
    let k_hi = (l_tgt / fpy).ceil() as i32 + 2;
    let mut out = Vec::with_capacity(512);
    let margin = 0.45;
    for k in k_lo..=k_hi {
        let ox = k as f64 * fpx + x_shift;
        let oy = k as f64 * fpy;
        for &[sx, sy, sa] in &cry.squares {
            let lx = sx + ox;
            let ly = sy + oy;
            let (wx, wy, wa) = if transpose {
                (ly, lx, normalize_angle(-sa))
            } else {
                (lx, ly, normalize_angle(sa))
            };
            if wx < margin || wx > l_tgt - margin || wy < margin || wy > l_tgt - margin {
                continue;
            }
            if let Some((a, b, c)) = clip_plane {
                if a * wx + b * wy > c {
                    continue;
                }
            }
            out.push(Square {
                x: wx,
                y: wy,
                angle: wa,
            });
        }
    }
    out
}

fn adjust_to_n_endcap(mut sq: Vec<Square>, n: usize, l_tgt: f64) -> Vec<Square> {
    while sq.len() > n {
        let m = sq.len();
        let mut worst_i = 0usize;
        let mut worst_sc = f64::NEG_INFINITY;
        for i in 0..m {
            let a = sq[i];
            let mut ov = 0.0;
            for j in 0..m {
                if i == j {
                    continue;
                }
                let b = sq[j];
                if (a.x - b.x).abs() < 1.45 && (a.y - b.y).abs() < 1.45 {
                    let o = sat_overlap_exact(a, b, 1.0);
                    if o > 0.0 {
                        ov += o;
                    }
                }
            }
            let r = 0.5 * (a.angle.cos().abs() + a.angle.sin().abs());
            let prot = (r - a.x)
                .max(a.x + r - l_tgt)
                .max(r - a.y)
                .max(a.y + r - l_tgt)
                .max(0.0);
            let sc = ov * 100.0 + prot * 5.0;
            if sc > worst_sc {
                worst_sc = sc;
                worst_i = i;
            }
        }
        sq.swap_remove(worst_i);
    }

    if sq.len() < n {
        let step = 0.45;
        let ng = ((l_tgt - 1.1) / step).max(2.0).ceil() as usize;
        while sq.len() < n {
            let mut best_sc = -1.0f64;
            let mut best_xy = (0.5 * l_tgt, 0.5 * l_tgt);
            for iy in 0..=ng {
                let y = 0.55 + (iy as f64 / ng as f64) * (l_tgt - 1.1).max(0.0);
                for ix in 0..=ng {
                    let x = 0.55 + (ix as f64 / ng as f64) * (l_tgt - 1.1).max(0.0);
                    let d2 = sq
                        .iter()
                        .map(|s| (s.x - x) * (s.x - x) + (s.y - y) * (s.y - y))
                        .fold(f64::INFINITY, f64::min);
                    let near_end = y < 5.5 || y > l_tgt - 5.5;
                    let sc = d2 * if near_end { 1.1 } else { 1.0 };
                    if sc > best_sc {
                        best_sc = sc;
                        best_xy = (x, y);
                    }
                }
            }
            sq.push(Square {
                x: best_xy.0,
                y: best_xy.1,
                angle: 0.0,
            });
        }
    }
    sq
}

fn pack_into_cavity_record(
    squares: Vec<Square>,
    l_tgt: f64,
    two_band: bool,
    tag_id: u32,
) -> Option<CavityRecord> {
    let n = squares.len();
    let mut cap = 5.5f64;
    loop {
        let mut free_mask = vec![false; n];
        for (i, s) in squares.iter().enumerate() {
            let in_end = s.y < cap || s.y > l_tgt - cap
                || (two_band && (s.x < cap || s.x > l_tgt - cap));
            if in_end {
                free_mask[i] = true;
            }
        }
        // Always include any overlapping square in free_mask
        for i in 0..n {
            if free_mask[i] {
                continue;
            }
            let a = squares[i];
            for j in (i + 1)..n {
                let b = squares[j];
                if (a.x - b.x).abs() < 1.45 && (a.y - b.y).abs() < 1.45 {
                    if sat_overlap_exact(a, b, 1.0) > 1e-6 {
                        free_mask[i] = true;
                        free_mask[j] = true;
                    }
                }
            }
        }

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
            let mut s = squares[i];
            if free_mask[i] {
                let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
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
        let m = free.len() + bnd.len() + guard.len();
        if m <= MAX_CAV_M && !free.is_empty() {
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
        if cap <= 2.0 {
            return None;
        }
        cap -= 1.0;
    }
}

fn load_pub_best(path: &Path) -> Result<Vec<f64>, String> {
    let txt = fs::read_to_string(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let v: serde_json::Value = serde_json::from_str(&txt).map_err(|e| format!("parse: {}", e))?;
    let arr = v.as_array().ok_or("pub-best not array")?;
    Ok(arr
        .iter()
        .map(|it| it.as_f64().unwrap_or(f64::NAN))
        .collect())
}

pub fn run_periodic_promote(
    atlas_path: &Path,
    store_dir: &Path,
    pub_best_path: &Path,
    target_ns: &[usize],
    out_cav_dir: &Path,
    threads: usize,
) -> Result<(), String> {
    let txt = fs::read_to_string(atlas_path).map_err(|e| format!("read atlas {}: {}", atlas_path.display(), e))?;
    let atlas: Vec<PeriodicCrystal> =
        serde_json::from_str(&txt).map_err(|e| format!("parse atlas: {}", e))?;
    let store = load_all_store(store_dir);
    let pub_best = load_pub_best(pub_best_path)?;
    fs::create_dir_all(out_cav_dir).map_err(|e| format!("mkdir {}: {}", out_cav_dir.display(), e))?;

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("rayon build: {}", e))?;

    for &n in target_ns {
        let Some((_, cur_l)) = store.get(n).and_then(|o| o.as_ref()) else {
            continue;
        };
        let cur_l = *cur_l;
        let pub_l = pub_best
            .get(n - 1)
            .copied()
            .filter(|x| x.is_finite())
            .unwrap_or(cur_l);
        let k = (pub_l + 1e-9).floor() as usize;
        let f_cur = cur_l - k as f64;
        let l_targets = if pub_l < cur_l - 1e-5 {
            [pub_l, 0.5 * (pub_l + cur_l)]
        } else {
            [cur_l - 0.001, cur_l - 0.0003]
        };

        let mut compat: Vec<&PeriodicCrystal> = atlas
            .iter()
            .filter(|c| c.f_min <= f_cur + 0.008 && c.w_int + 4 <= k && c.gain > 0)
            .collect();
        compat.sort_by(|a, b| {
            b.gain_per_row
                .partial_cmp(&a.gain_per_row)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.f_min.partial_cmp(&b.f_min).unwrap_or(std::cmp::Ordering::Equal))
        });
        compat.truncate(6);
        if compat.is_empty() {
            println!("[pstr-promote] n={:4} cur={:.6} compat=0", n, cur_l);
            continue;
        }

        // Build 1-band and 2-band L-pair tiling jobs
        let mut jobs: Vec<(usize, Option<usize>, f64, f64, bool, u32)> = Vec::new();
        let mut tid = 0u32;
        for (ci, c) in compat.iter().enumerate() {
            for &lt in &l_targets {
                let x_center = 0.5 * (lt - c.w_min);
                for &xs in &[1.0, x_center.round().max(1.0), (lt - c.w_min - 1.0).floor().max(1.0)] {
                    jobs.push((ci, None, lt, xs, false, 1000 + tid));
                    tid += 1;
                }
                if c.w_int * 2 + 2 <= k {
                    // 2-band L-pair of crystal with its transpose
                    jobs.push((ci, Some(ci), lt, 0.5, true, 2000 + tid));
                    tid += 1;
                }
            }
        }

        let built: Vec<(usize, Option<CavityRecord>)> = pool.install(|| {
            jobs.par_iter()
                .map_init(
                    || HighsMipCtx::new(1.5),
                    |mip_ctx, &(ci, c2_opt, lt, xs, two_band, tag)| {
                        let c1 = compat[ci];
                        let t_tiled = if let Some(c2i) = c2_opt {
                            let c2 = compat[c2i];
                            let a = tile_crystal_into_box(c1, lt, xs, false, Some((1.0, -1.0, 1.2)));
                            let b = tile_crystal_into_box(c2, lt, xs, true, Some((-1.0, 1.0, 1.2)));
                            let mut adj: Vec<Vec<usize>> = vec![Vec::new(); a.len()];
                            for (ai, &sa) in a.iter().enumerate() {
                                for (bi, &sb) in b.iter().enumerate() {
                                    if (sa.x - sb.x).abs() < 1.45 && (sa.y - sb.y).abs() < 1.45 {
                                        if sat_overlap_exact(sa, sb, 0.985) > 0.0 {
                                            adj[ai].push(bi);
                                        }
                                    }
                                }
                            }
                            let (ka, kb) = bipartite_mis(a.len(), b.len(), &adj);
                            let mut m = Vec::with_capacity(ka.len() + kb.len());
                            for ai in ka { m.push(a[ai]); }
                            for bi in kb { m.push(b[bi]); }
                            m
                        } else {
                            tile_crystal_into_box(c1, lt, xs, false, None)
                        };
                        let u_milp = milp_upright_refill(mip_ctx, &t_tiled, lt, 0.015);
                        let raw_cnt = u_milp.len() + t_tiled.len();
                        if raw_cnt + 4 < n {
                            return (raw_cnt, None);
                        }
                        let mut sq = u_milp;
                        sq.extend_from_slice(&t_tiled);
                        sq = adjust_to_n_endcap(sq, n, lt);
                        let cav = pack_into_cavity_record(sq, lt, two_band, tag);
                        (raw_cnt, cav)
                    },
                )
                .collect()
        });

        let best_cnt = built.iter().map(|x| x.0).max().unwrap_or(0);
        let mut cavs: Vec<CavityRecord> = built.into_iter().filter_map(|x| x.1).collect();
        cavs.truncate(32);
        if !cavs.is_empty() {
            let out_bin = out_cav_dir.join(format!("cav_{}.bin", n));
            write_cavf_file(&out_bin, n, pub_l.min(cur_l), &cavs)?;
            println!(
                "[pstr-promote] n={:4} cur={:.6} compat={} best_raw={} cavs={} -> {}",
                n, cur_l, compat.len(), best_cnt, cavs.len(), out_bin.display()
            );
        } else {
            println!(
                "[pstr-promote] n={:4} cur={:.6} compat={} best_raw={} cavs=0",
                n, cur_l, compat.len(), best_cnt
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_periodic_lp_and_tiling_45deg() {
        // Exact feasible (px=1, py=1, w=3, m=2) 45-deg strip accounting for the +1/row left-tooth overhang.
        // At 45 deg, sq0 clears left_tooth(0, k=1)=(0.5, 1.5) at x = 0.5 + sqrt(2)/2 = 1.2071,
        // sq1 sits sqrt(2) right at x = 2.6213, and right_tooth(0, k=0)=(W+0.5, 0.5) closes at W = 3.3284.
        let sq = vec![
            Square {
                x: 1.25,
                y: 0.5,
                angle: std::f64::consts::FRAC_PI_4,
            },
            Square {
                x: 2.70,
                y: 0.5,
                angle: std::f64::consts::FRAC_PI_4,
            },
        ];
        let mut ctx = HighsCtx::new();
        let res = slp_periodic_compact(&mut ctx, &sq, 1, 1, 3, 0, 0, 3.90, 2e-8, 80);
        assert!(res.is_some(), "periodic LP failed on 45-deg sanity strip");
        let (opt_sq, w_min, ov) = res.unwrap();
        assert!(ov <= 0.0, "periodic overlap must be <= 0, got {}", ov);
        assert!(w_min < 3.55, "expected W_min < 3.55 for 45-deg strip, got {}", w_min);
        let ov0 = periodic_max_overlap(&opt_sq, 1, 1, 3, 0, 0, w_min, 0.0);
        assert!(ov0 <= 0.0, "zero-clearance periodic ov must be <= 0, got {}", ov0);

        // Verify tiling produces zero internal overlap!
        let cry = PeriodicCrystal {
            px: 1,
            py: 1,
            w_int: 3,
            m: 2,
            dy_mode: 0,
            sr: 0,
            w_min,
            f_min: w_min - 3.0,
            gain: -1,
            gain_per_row: -1.0,
            max_ov: ov0,
            squares: opt_sq.into_iter().map(|s| [s.x, s.y, s.angle]).collect(),
        };
        let tiled = tile_crystal_into_box(&cry, 12.0, 2.0, false, None);
        assert!(tiled.len() >= 12, "expected >=12 tiled squares, got {}", tiled.len());
        assert!(max_overlap(&tiled, 0.0) <= 1e-12, "tiled strip overlap must be ~0");
    }

    #[test]
    fn test_periodic_lp_analytic_gradient_and_tilted() {
        // Test analytic vertex-edge rotational derivative on a tilted (px=1, py=1, w=3, sr=0, m=2)
        // strip starting with a slight rotational overlap that requires torque to resolve cleanly.
        let sq = vec![
            Square {
                x: 1.24,
                y: 0.50,
                angle: 0.65,
            },
            Square {
                x: 2.66,
                y: 0.50,
                angle: 0.85,
            },
        ];
        let mut ctx = HighsCtx::new();
        let res = slp_periodic_compact(&mut ctx, &sq, 1, 1, 3, 0, 0, 3.45, 2e-8, 80);
        assert!(res.is_some(), "analytic periodic LP failed on tilted pair");
        let (opt_sq, w_min, ov_cert) = res.unwrap();
        assert!(ov_cert <= 0.0, "cert overlap must be <= 0, got {}", ov_cert);
        let ov0 = periodic_max_overlap(&opt_sq, 1, 1, 3, 0, 0, w_min, 0.0);
        assert!(ov0 <= 0.0, "zero-clearance overlap must be <= 0, got {}", ov0);
        assert!(w_min < 3.40, "expected analytic LP to shrink tilted strip below 3.40, got {}", w_min);
    }
}
