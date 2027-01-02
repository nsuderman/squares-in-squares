use crate::dd_sat::{center_packing, certify_dd_and_dilate};
use crate::geom::{max_overlap, measure_side, SpatialGrid};
use crate::model::{Packing, Square};
use std::ffi::{c_void, CString};
use std::os::raw::c_int;

pub struct HighsCtx {
    ptr: *mut c_void,
    inf: f64,
}

unsafe impl Send for HighsCtx {}

impl HighsCtx {
    pub fn new() -> Self {
        unsafe {
            let ptr = highs_sys::Highs_create();
            assert!(!ptr.is_null(), "Highs_create returned null");
            let inf = highs_sys::Highs_getInfinity(ptr);
            let opt_out = CString::new("output_flag").unwrap();
            let opt_thr = CString::new("threads").unwrap();
            let opt_par = CString::new("parallel").unwrap();
            let val_off = CString::new("off").unwrap();
            let opt_solver = CString::new("solver").unwrap();
            let val_ipm = CString::new("ipm").unwrap();
            let opt_xo = CString::new("run_crossover").unwrap();
            let opt_it = CString::new("ipm_optimality_tolerance").unwrap();
            let opt_pre = CString::new("presolve").unwrap();
            let val_on = CString::new("on").unwrap();
            let opt_ptol = CString::new("primal_feasibility_tolerance").unwrap();
            let opt_dtol = CString::new("dual_feasibility_tolerance").unwrap();
            let opt_tl = CString::new("time_limit").unwrap();
            highs_sys::Highs_setBoolOptionValue(ptr, opt_out.as_ptr(), 0);
            highs_sys::Highs_setIntOptionValue(ptr, opt_thr.as_ptr(), 1);
            highs_sys::Highs_setStringOptionValue(ptr, opt_par.as_ptr(), val_off.as_ptr());
            highs_sys::Highs_setStringOptionValue(ptr, opt_solver.as_ptr(), val_ipm.as_ptr());
            highs_sys::Highs_setStringOptionValue(ptr, opt_xo.as_ptr(), val_off.as_ptr());
            highs_sys::Highs_setDoubleOptionValue(ptr, opt_it.as_ptr(), 1e-9);
            highs_sys::Highs_setStringOptionValue(ptr, opt_pre.as_ptr(), val_on.as_ptr());
            highs_sys::Highs_setDoubleOptionValue(ptr, opt_ptol.as_ptr(), 1e-9);
            highs_sys::Highs_setDoubleOptionValue(ptr, opt_dtol.as_ptr(), 1e-9);
            highs_sys::Highs_setDoubleOptionValue(ptr, opt_tl.as_ptr(), 10.0);
            Self { ptr, inf }
        }
    }

    pub fn set_time_limit(&mut self, secs: f64) {
        unsafe {
            let opt_tl = CString::new("time_limit").unwrap();
            highs_sys::Highs_setDoubleOptionValue(self.ptr, opt_tl.as_ptr(), secs.max(0.1));
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn solve_rowwise(
        &mut self,
        num_col: usize,
        num_row: usize,
        col_cost: &[f64],
        col_lower: &[f64],
        col_upper: &[f64],
        row_lower: &[f64],
        row_upper: &[f64],
        a_start: &[c_int],
        a_index: &[c_int],
        a_value: &[f64],
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let num_nz = a_value.len();
        unsafe {
            highs_sys::Highs_clearModel(self.ptr);
            let st = highs_sys::Highs_passLp(
                self.ptr,
                num_col as c_int,
                num_row as c_int,
                num_nz as c_int,
                highs_sys::kHighsMatrixFormatRowwise,
                highs_sys::kHighsObjSenseMinimize,
                0.0,
                col_cost.as_ptr(),
                col_lower.as_ptr(),
                col_upper.as_ptr(),
                row_lower.as_ptr(),
                row_upper.as_ptr(),
                a_start.as_ptr(),
                a_index.as_ptr(),
                a_value.as_ptr(),
            );
            if st == highs_sys::kHighsStatusError {
                return None;
            }
            let rst = highs_sys::Highs_run(self.ptr);
            if rst == highs_sys::kHighsStatusError {
                return None;
            }
            let mst = highs_sys::Highs_getModelStatus(self.ptr);
            if mst != highs_sys::kHighsModelStatusOptimal {
                return None;
            }
            let mut col_val = vec![0.0f64; num_col];
            let mut col_dual = vec![0.0f64; num_col];
            let mut row_val = vec![0.0f64; num_row];
            let mut row_dual = vec![0.0f64; num_row];
            let gst = highs_sys::Highs_getSolution(
                self.ptr,
                col_val.as_mut_ptr(),
                col_dual.as_mut_ptr(),
                row_val.as_mut_ptr(),
                row_dual.as_mut_ptr(),
            );
            if gst == highs_sys::kHighsStatusError {
                return None;
            }
            Some((col_val, row_dual))
        }
    }
}

impl Default for HighsCtx {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for HighsCtx {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                highs_sys::Highs_destroy(self.ptr);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub struct SlpResult {
    pub packing: Packing,
    pub l_side: f64,
    pub forces: Vec<f64>,
    pub fx: f64,
    pub fy: f64,
    pub steps: usize,
}

struct RowMeta {
    kind: u8, // 0=left, 1=right, 2=bottom, 3=top, 4=pair
    a: usize,
    b: usize,
}

pub fn measure_wh(p: &Packing) -> (f64, f64) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in &p.squares {
        let (sa, ca) = s.angle.sin_cos();
        let r = 0.5 * (ca.abs() + sa.abs());
        min_x = min_x.min(s.x - r);
        max_x = max_x.max(s.x + r);
        min_y = min_y.min(s.y - r);
        max_y = max_y.max(s.y + r);
    }
    (max_x - min_x, max_y - min_y)
}

pub fn center_packing_rect(p: &mut Packing) {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in &p.squares {
        let (sa, ca) = s.angle.sin_cos();
        let r = 0.5 * (ca.abs() + sa.abs());
        min_x = min_x.min(s.x - r);
        max_x = max_x.max(s.x + r);
        min_y = min_y.min(s.y - r);
        max_y = max_y.max(s.y + r);
    }
    let cx = 0.5 * (min_x + max_x);
    let cy = 0.5 * (min_y + max_y);
    for s in &mut p.squares {
        s.x -= cx;
        s.y -= cy;
    }
}

/// Build and solve one trust-region linearized Contact-LP around `p` centered at `[-L/2, +L/2]^2`.
/// Returns (new_packing_candidate, predicted_dl, forces, fx, fy).
#[derive(Clone, Debug)]
pub struct ForceGraph {
    pub forces: Vec<f64>,
    pub fx: f64,
    pub fy: f64,
    pub edges: Vec<(usize, usize, f64)>,
}

fn solve_one_lp(
    ctx: &mut HighsCtx,
    p: &Packing,
    l_box: f64,
    clearance: f64,
    delta_xy: f64,
    delta_th: f64,
    slack_penalty: f64,
    repair_only: bool,
) -> Option<(Vec<f64>, f64, Vec<f64>, f64, f64)> {
    let (step, pred_dl, forces, fx, fy, _) = solve_one_lp_with_edges(
        ctx, p, l_box, l_box, false, clearance, delta_xy, delta_th, slack_penalty, repair_only,
    )?;
    Some((step, pred_dl, forces, fx, fy))
}

#[allow(clippy::too_many_arguments)]
fn solve_one_lp_box(
    ctx: &mut HighsCtx,
    p: &Packing,
    w_box: f64,
    h_box: f64,
    fix_h: bool,
    clearance: f64,
    delta_xy: f64,
    delta_th: f64,
    slack_penalty: f64,
    repair_only: bool,
) -> Option<(Vec<f64>, f64, Vec<f64>, f64, f64)> {
    let (step, pred_dl, forces, fx, fy, _) = solve_one_lp_with_edges(
        ctx, p, w_box, h_box, fix_h, clearance, delta_xy, delta_th, slack_penalty, repair_only,
    )?;
    Some((step, pred_dl, forces, fx, fy))
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn solve_one_lp_with_edges(
    ctx: &mut HighsCtx,
    p: &Packing,
    w_box: f64,
    h_box: f64,
    fix_h: bool,
    clearance: f64,
    delta_xy: f64,
    delta_th: f64,
    slack_penalty: f64,
    repair_only: bool,
) -> Option<(Vec<f64>, f64, Vec<f64>, f64, f64, Vec<(usize, usize, f64)>)> {
    let n = p.n;
    let base_cols = 3 * n + 3; // [dx_i, dy_i, dth_i]*n, u_x, u_y, dL (or dW when fix_h)
    let col_ux = 3 * n;
    let col_uy = 3 * n + 1;
    let col_dl = 3 * n + 2;

    let half_w = 0.5 * w_box;
    let half_h = 0.5 * h_box;
    let h_w = 0.5;
    let h_p = 0.5 * (1.0 + clearance);
    let inv_dxy = 1.0 / delta_xy;
    let th_scale = delta_th * inv_dxy; // dth = delta_th * tilde_dth = (delta_th/delta_xy) * delta_xy * tilde_dth

    // Precompute sin/cos and corner offsets (for side = 1 + clearance) once per square
    let mut sin_c = Vec::with_capacity(n);
    let mut cos_c = Vec::with_capacity(n);
    let mut corners = Vec::with_capacity(n);
    let mut flat = Vec::with_capacity(3 * n);
    for s in &p.squares {
        let (sa, ca) = s.angle.sin_cos();
        sin_c.push(sa);
        cos_c.push(ca);
        let dx1 = h_p * (ca - sa);
        let dy1 = h_p * (sa + ca);
        let dx2 = h_p * (-ca - sa);
        let dy2 = h_p * (-sa + ca);
        corners.push([(dx1, dy1), (dx2, dy2), (-dx1, -dy1), (-dx2, -dy2)]);
        flat.push(s.x);
        flat.push(s.y);
        flat.push(s.angle);
    }

    let mut a_start: Vec<c_int> = Vec::with_capacity(6 * n);
    let mut a_index: Vec<c_int> = Vec::with_capacity(32 * n);
    let mut a_value: Vec<f64> = Vec::with_capacity(32 * n);
    let mut row_lower: Vec<f64> = Vec::with_capacity(6 * n);
    let mut row_meta: Vec<RowMeta> = Vec::with_capacity(6 * n);
    let mut slack_rows: Vec<usize> = Vec::new();

    let wall_near = (0.03f64).max(2.5 * delta_xy + 1.5 * delta_th);
    let pair_near = (0.03f64).max(3.0 * delta_xy + 2.0 * delta_th);
    let kink_tol_w = (0.05f64).max(2.0 * delta_th);
    let kink_tol_p = (0.05f64).max(2.0 * delta_th);

    // 1. Exact dual-branch wall constraints in [-half_w + u_x, +half_w + u_x + dW] x [-half_h + u_y, +half_h + u_y (+ dL if !fix_h)]
    for i in 0..n {
        let si = p.squares[i];
        let sa = sin_c[i];
        let ca = cos_c[i];
        let r_exact = h_w * (ca.abs() + sa.abs());
        let d_left = si.x - r_exact + half_w;
        let d_right = half_w - (si.x + r_exact);
        let d_bot = si.y - r_exact + half_h;
        let d_top = half_h - (si.y + r_exact);

        let branches: &[f64] = if si.angle.abs() < kink_tol_w {
            &[1.0, -1.0]
        } else if si.angle > 0.0 {
            &[1.0]
        } else {
            &[-1.0]
        };

        for &sig in branches {
            let r_s = h_w * (ca + sig * sa);
            let rp_s = h_w * (-sa + sig * ca) * th_scale;

            if d_left < wall_near {
                let g = si.x - r_s + half_w;
                let ridx = row_lower.len();
                a_start.push(a_index.len() as c_int);
                a_index.push((3 * i) as c_int);
                a_value.push(1.0);
                a_index.push((3 * i + 2) as c_int);
                a_value.push(-rp_s);
                a_index.push(col_ux as c_int);
                a_value.push(-1.0);
                row_lower.push(-g * inv_dxy);
                row_meta.push(RowMeta { kind: 0, a: i, b: i });
                if g < 0.0 {
                    slack_rows.push(ridx);
                }
            }
            if d_right < wall_near {
                let g = half_w - si.x - r_s;
                let ridx = row_lower.len();
                a_start.push(a_index.len() as c_int);
                a_index.push((3 * i) as c_int);
                a_value.push(-1.0);
                a_index.push((3 * i + 2) as c_int);
                a_value.push(-rp_s);
                a_index.push(col_ux as c_int);
                a_value.push(1.0);
                a_index.push(col_dl as c_int);
                a_value.push(1.0);
                row_lower.push(-g * inv_dxy);
                row_meta.push(RowMeta { kind: 1, a: i, b: i });
                if g < 0.0 {
                    slack_rows.push(ridx);
                }
            }
            if d_bot < wall_near {
                let g = si.y - r_s + half_h;
                let ridx = row_lower.len();
                a_start.push(a_index.len() as c_int);
                a_index.push((3 * i + 1) as c_int);
                a_value.push(1.0);
                a_index.push((3 * i + 2) as c_int);
                a_value.push(-rp_s);
                a_index.push(col_uy as c_int);
                a_value.push(-1.0);
                row_lower.push(-g * inv_dxy);
                row_meta.push(RowMeta { kind: 2, a: i, b: i });
                if g < 0.0 {
                    slack_rows.push(ridx);
                }
            }
            if d_top < wall_near {
                let g = half_h - si.y - r_s;
                let ridx = row_lower.len();
                a_start.push(a_index.len() as c_int);
                a_index.push((3 * i + 1) as c_int);
                a_value.push(-1.0);
                a_index.push((3 * i + 2) as c_int);
                a_value.push(-rp_s);
                a_index.push(col_uy as c_int);
                a_value.push(1.0);
                if !fix_h {
                    a_index.push(col_dl as c_int);
                    a_value.push(1.0);
                }
                row_lower.push(-g * inv_dxy);
                row_meta.push(RowMeta { kind: 3, a: i, b: i });
                if g < 0.0 {
                    slack_rows.push(ridx);
                }
            }
        }
    }

    // 2. Exact kink-free vertex-against-edge pairwise constraints
    let max_d = (1.0 + clearance) * std::f64::consts::SQRT_2 + pair_near + 0.02;
    let max_d2 = max_d * max_d;
    let mut grid = SpatialGrid::new(max_d + 0.05);
    grid.build(&flat, n);

    grid.for_each_pair(&flat, n, |i, j| {
        let si = p.squares[i];
        let sj = p.squares[j];
        let dx = sj.x - si.x;
        let dy = sj.y - si.y;
        if dx * dx + dy * dy >= max_d2 {
            return;
        }
        let sci = sin_c[i];
        let cci = cos_c[i];
        let scj = sin_c[j];
        let ccj = cos_c[j];

        // Relative angle cos/sin
        let cdt = (ccj * cci + scj * sci).abs();
        let sdt = (scj * cci - ccj * sci).abs();
        let limit = h_p + h_p * (cdt + sdt);

        let p0 = dx * cci + dy * sci;
        let p1 = -dx * sci + dy * cci;
        let p2 = dx * ccj + dy * scj;
        let p3 = -dx * scj + dy * ccj;

        let gaps = [p0.abs() - limit, p1.abs() - limit, p2.abs() - limit, p3.abs() - limit];
        let mut k_best = 0usize;
        let mut g_best = gaps[0];
        for k in 1..4 {
            if gaps[k] > g_best {
                g_best = gaps[k];
                k_best = k;
            }
        }
        if g_best >= pair_near {
            return;
        }

        // Determine owner A, intruder B, and outward normal n pointing A -> B
        let (owner, intr, nx, ny) = match k_best {
            0 => {
                let sgn = if p0 >= 0.0 { 1.0 } else { -1.0 };
                (i, j, sgn * cci, sgn * sci)
            }
            1 => {
                let sgn = if p1 >= 0.0 { 1.0 } else { -1.0 };
                (i, j, -sgn * sci, sgn * cci)
            }
            2 => {
                let sgn = if p2 >= 0.0 { -1.0 } else { 1.0 };
                (j, i, sgn * ccj, sgn * scj)
            }
            _ => {
                let sgn = if p3 >= 0.0 { -1.0 } else { 1.0 };
                (j, i, -sgn * scj, sgn * ccj)
            }
        };

        let sa = p.squares[owner];
        let sb = p.squares[intr];
        let mut v_info = [(0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64); 4];
        for (m, &(rx, ry)) in corners[intr].iter().enumerate() {
            let wx = sb.x + rx - sa.x;
            let wy = sb.y + ry - sa.y;
            let gm = nx * wx + ny * wy - h_p;
            v_info[m] = (gm, wx, wy, rx, ry);
        }
        v_info.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

        let m_count = if v_info[1].0 - v_info[0].0 < kink_tol_p { 2 } else { 1 };
        for &(gm, wx, wy, rx, ry) in &v_info[..m_count] {
            let ridx = row_lower.len();
            a_start.push(a_index.len() as c_int);
            let at_a = (-ny * wx + nx * wy) * th_scale;
            let at_b = (-nx * ry + ny * rx) * th_scale;

            a_index.push((3 * owner) as c_int);
            a_value.push(-nx);
            a_index.push((3 * owner + 1) as c_int);
            a_value.push(-ny);
            a_index.push((3 * owner + 2) as c_int);
            a_value.push(at_a);

            a_index.push((3 * intr) as c_int);
            a_value.push(nx);
            a_index.push((3 * intr + 1) as c_int);
            a_value.push(ny);
            a_index.push((3 * intr + 2) as c_int);
            a_value.push(at_b);

            row_lower.push(-gm * inv_dxy);
            row_meta.push(RowMeta {
                kind: 4,
                a: owner,
                b: intr,
            });
            if gm < 0.0 {
                slack_rows.push(ridx);
            }
        }
    });

    let num_row = row_lower.len();
    if num_row == 0 {
        return None;
    }

    // Attach elastic slack columns s_k >= 0 on violated rows so LP is always feasible
    let num_slacks = slack_rows.len();
    let num_col = base_cols + num_slacks;
    let mut slack_map = vec![Vec::<c_int>::new(); num_row];
    for (s_i, &ridx) in slack_rows.iter().enumerate() {
        slack_map[ridx].push((base_cols + s_i) as c_int);
    }

    // If any slacks exist, rebuild rowwise CSR inserting the +1 slack entry in each violated row
    let (final_start, final_index, final_value) = if num_slacks == 0 {
        (a_start, a_index, a_value)
    } else {
        let mut ns = Vec::with_capacity(num_row);
        let mut ni = Vec::with_capacity(a_index.len() + num_slacks);
        let mut nv = Vec::with_capacity(a_value.len() + num_slacks);
        for r in 0..num_row {
            let beg = a_start[r] as usize;
            let end = if r + 1 < num_row {
                a_start[r + 1] as usize
            } else {
                a_index.len()
            };
            ns.push(ni.len() as c_int);
            ni.extend_from_slice(&a_index[beg..end]);
            nv.extend_from_slice(&a_value[beg..end]);
            for &scol in &slack_map[r] {
                ni.push(scol);
                nv.push(1.0);
            }
        }
        (ns, ni, nv)
    };

    let mut col_cost = vec![0.0f64; num_col];
    col_cost[col_dl] = if repair_only { 1e-2 } else { 1.0 };
    let sp_use = if repair_only { 1.0 } else { slack_penalty };
    for sc in col_cost[base_cols..].iter_mut() {
        *sc = sp_use;
    }

    let mut col_lower = vec![-1.0f64; num_col];
    let mut col_upper = vec![1.0f64; num_col];
    col_lower[col_dl] = -2.0;
    col_upper[col_dl] = 2.0;
    for i in base_cols..num_col {
        col_lower[i] = 0.0;
        col_upper[i] = ctx.inf;
    }
    let row_upper = vec![ctx.inf; num_row];

    let (col_val, row_dual) = ctx.solve_rowwise(
        num_col,
        num_row,
        &col_cost,
        &col_lower,
        &col_upper,
        &row_lower,
        &row_upper,
        &final_start,
        &final_index,
        &final_value,
    )?;

    let mut step = vec![0.0f64; 3 * n];
    for i in 0..n {
        step[3 * i] = col_val[3 * i] * delta_xy;
        step[3 * i + 1] = col_val[3 * i + 1] * delta_xy;
        step[3 * i + 2] = col_val[3 * i + 2] * delta_th;
    }
    let pred_dl = col_val[col_dl] * delta_xy;

    // Extract KKT load-bearing forces F_i and pinning split (Fx, Fy)
    let mut forces = vec![0.0f64; n];
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    let mut fl = 0.0f64;
    let mut fr = 0.0f64;
    let mut fb = 0.0f64;
    let mut ft = 0.0f64;
    for (r, meta) in row_meta.iter().enumerate() {
        let lam = row_dual[r].max(0.0);
        if lam <= 0.0 {
            continue;
        }
        match meta.kind {
            0 => {
                fl += lam;
                forces[meta.a] += lam;
            }
            1 => {
                fr += lam;
                forces[meta.a] += lam;
            }
            2 => {
                fb += lam;
                forces[meta.a] += lam;
            }
            3 => {
                ft += lam;
                forces[meta.a] += lam;
            }
            _ => {
                forces[meta.a] += lam;
                forces[meta.b] += lam;
                let (u, v) = if meta.a < meta.b {
                    (meta.a, meta.b)
                } else {
                    (meta.b, meta.a)
                };
                edges.push((u, v, lam));
            }
        }
    }
    let fx = 0.5 * (fl + fr);
    let fy = 0.5 * (fb + ft);
    let sum_f = fx + fy;
    let (fx_n, fy_n) = if sum_f > 1e-12 {
        (fx / sum_f, fy / sum_f)
    } else {
        (0.5, 0.5)
    };

    Some((step, pred_dl, forces, fx_n, fy_n, edges))
}

/// Extract KKT dual node loads, wall pinning split (fx, fy), and active pair edges
/// `(a, b, lam)` filtered to `lam > 1e-5 * max_edge_lam` sorted descending by `lam`.
pub fn extract_force_graph(start: &Packing, clearance: f64) -> Option<ForceGraph> {
    let mut p = start.clone();
    center_packing(&mut p);
    let cur_l = measure_side(&p);
    let mut ctx = HighsCtx::new();
    ctx.set_time_limit(5.0);
    let try_extract = |ctx: &mut HighsCtx, clr: f64| -> Option<ForceGraph> {
        let (_, _, forces, fx, fy, mut edges) = solve_one_lp_with_edges(
            ctx, &p, cur_l, cur_l, false, clr, 1e-4, 1.5e-4, 1e4, false,
        )?;
        let max_edge = edges.iter().map(|e| e.2).fold(0.0f64, f64::max);
        let thr = 1e-5 * max_edge;
        if max_edge > 0.0 {
            edges.retain(|e| e.2 > thr);
        } else {
            edges.clear();
        }
        // Merge duplicate edges between the same pair (vertex-edge double rows)
        edges.sort_by_key(|e| (e.0, e.1));
        let mut merged: Vec<(usize, usize, f64)> = Vec::with_capacity(edges.len());
        for (a, b, lam) in edges {
            if let Some(last) = merged.last_mut() {
                if last.0 == a && last.1 == b {
                    last.2 += lam;
                    continue;
                }
            }
            merged.push((a, b, lam));
        }
        merged.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        Some(ForceGraph {
            forces,
            fx,
            fy,
            edges: merged,
        })
    };
    let res = try_extract(&mut ctx, clearance);
    if let Some(fg) = res {
        let max_f = fg.forces.iter().copied().fold(0.0f64, f64::max);
        if max_f > 0.0 {
            return Some(fg);
        }
    }
    if clearance == 0.0 {
        return try_extract(&mut ctx, 1e-13);
    }
    None
}

fn apply_step(p: &Packing, step: &[f64], alpha: f64) -> Packing {
    let mut sqs = Vec::with_capacity(p.n);
    for (i, s) in p.squares.iter().enumerate() {
        sqs.push(Square {
            x: s.x + alpha * step[3 * i],
            y: s.y + alpha * step[3 * i + 1],
            angle: s.angle + alpha * step[3 * i + 2],
        });
    }
    Packing { n: p.n, squares: sqs }
}

/// Trust-region Sequential Linear Programming (SLP) Contact-LP compactor with
/// Second-Order Correction (SOC), KKT dual force extraction, and Double-Double certification.
pub fn slp_compact_with_ctx(
    ctx: &mut HighsCtx,
    start: &Packing,
    clearance: f64,
    max_steps: usize,
    init_delta: f64,
    min_delta: f64,
) -> Option<SlpResult> {
    let mut p = start.clone();
    center_packing(&mut p);
    let mut cur_l = measure_side(&p);
    let mut cur_ov = max_overlap(&p.squares, clearance);
    let mut delta = init_delta;
    let mut last_forces = vec![0.0f64; p.n];
    let mut last_fx = 0.5;
    let mut last_fy = 0.5;
    let mut steps_done = 0usize;

    // Phase 1: Dedicated overlap-repair LP (col_cost[dL] = 0, minimize sum of slacks)
    if cur_ov > 0.0 {
        let mut r_delta = (4.0 * cur_ov).clamp(1e-4, 0.025);
        for _ in 0..8 {
            if cur_ov <= 0.0 || r_delta < 1e-10 {
                break;
            }
            let d_th = (r_delta * 1.5).min(0.15);
            let Some((step, _, forces, fx, fy)) =
                solve_one_lp(ctx, &p, cur_l, clearance, r_delta, d_th, 1.0, true)
            else {
                r_delta *= 0.35;
                continue;
            };
            steps_done += 1;
            last_forces = forces;
            last_fx = fx;
            last_fy = fy;

            let mut accepted = false;
            for &alpha in &[1.0, 0.5, 0.25] {
                let mut cand = apply_step(&p, &step, alpha);
                center_packing(&mut cand);
                let cand_ov = max_overlap(&cand.squares, clearance);
                if cand_ov <= 0.0 || cand_ov < cur_ov * 0.85 {
                    p = cand;
                    cur_l = measure_side(&p);
                    cur_ov = cand_ov;
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                r_delta *= 0.35;
            } else if cur_ov > 0.0 {
                r_delta = r_delta.min((4.0 * cur_ov.sqrt()).max(1e-7));
            }
        }
        delta = init_delta;
    }

    // Phase 2: Trust-region min-dL SLP compaction loop
    let mut in_repair = cur_ov > 0.0;

    for _ in 0..max_steps {
        if delta < min_delta && !in_repair {
            break;
        }
        let delta_xy = delta;
        let delta_th = (delta * 1.5).min(0.12);
        let slack_pen = if in_repair { 1e3 } else { 1e5 };

        let Some((step, pred_dl, forces, fx, fy)) =
            solve_one_lp(ctx, &p, cur_l, clearance, delta_xy, delta_th, slack_pen, in_repair)
        else {
            delta *= 0.25;
            if delta < min_delta {
                break;
            }
            continue;
        };
        steps_done += 1;
        last_forces = forces;
        last_fx = fx;
        last_fy = fy;

        let mut cand = apply_step(&p, &step, 1.0);
        center_packing(&mut cand);
        let mut cand_l = measure_side(&cand);
        let mut cand_ov = max_overlap(&cand.squares, clearance);

        // Second-Order Correction (SOC) if small curvature overshoot occurred
        if cand_ov > 0.0 && cand_ov <= 5e-3 {
            let mut soc_p = cand.clone();
            let mut soc_l = cand_l;
            let mut soc_ov = cand_ov;
            for _soc in 0..2 {
                let d_soc = delta.min((4.0 * soc_ov.sqrt()).max(1e-8));
                let Some((sstep, _, _, _, _)) = solve_one_lp(
                    ctx,
                    &soc_p,
                    soc_l.max(cur_l - delta * 2.0),
                    clearance,
                    d_soc,
                    (d_soc * 1.5).min(0.08),
                    1.0,
                    true,
                ) else {
                    break;
                };
                let mut next = apply_step(&soc_p, &sstep, 1.0);
                center_packing(&mut next);
                let next_l = measure_side(&next);
                let next_ov = max_overlap(&next.squares, clearance);
                if next_ov < soc_ov * 0.5 {
                    soc_p = next;
                    soc_l = next_l;
                    soc_ov = next_ov;
                    if soc_ov <= 0.0 {
                        break;
                    }
                } else {
                    break;
                }
            }
            if soc_ov < cand_ov {
                cand = soc_p;
                cand_l = soc_l;
                cand_ov = soc_ov;
            }
        }

        let accept = if in_repair {
            cand_ov < cur_ov * 0.7 || (cand_ov <= 0.0)
        } else {
            cand_ov <= 0.0 && cand_l < cur_l - 1e-15
        };

        if accept {
            let actual_red = cur_l - cand_l;
            p = cand;
            cur_l = cand_l;
            cur_ov = cand_ov;
            if in_repair && cur_ov <= 0.0 {
                in_repair = false;
            }
            if !in_repair {
                let rho = if pred_dl < -1e-15 {
                    actual_red / (-pred_dl)
                } else {
                    0.0
                };
                if rho > 0.75 {
                    delta = (delta * 1.8).min(0.05);
                } else if rho < 0.25 {
                    delta *= 0.5;
                }
                if pred_dl.abs() < 1e-13 && actual_red < 1e-13 && delta < 1e-6 {
                    break;
                }
            }
        } else {
            // Try backtracking once if not in repair mode
            let mut bt_ok = false;
            if !in_repair {
                for &alpha in &[0.5, 0.25] {
                    let mut bt = apply_step(&p, &step, alpha);
                    center_packing(&mut bt);
                    let bt_l = measure_side(&bt);
                    let bt_ov = max_overlap(&bt.squares, clearance);
                    if bt_ov <= 0.0 && bt_l < cur_l - 1e-15 {
                        p = bt;
                        cur_l = bt_l;
                        cur_ov = bt_ov;
                        delta *= 0.5;
                        bt_ok = true;
                        break;
                    }
                }
            }
            if !bt_ok {
                delta *= 0.25;
                if !in_repair && pred_dl.abs() < 1e-14 {
                    break;
                }
            }
        }
    }

    // If still overlapping slightly, allow one quick repair dilation to reach feasibility
    if max_overlap(&p.squares, clearance) > 0.0 {
        let ov = max_overlap(&p.squares, clearance);
        if ov > 1e-4 {
            return None;
        }
    }

    center_packing(&mut p);
    let final_l = certify_dd_and_dilate(&mut p, clearance.max(1.5e-13)).ok()?;
    Some(SlpResult {
        packing: p,
        l_side: final_l,
        forces: last_forces,
        fx: last_fx,
        fy: last_fy,
        steps: steps_done,
    })
}

pub fn slp_compact(start: &Packing, clearance: f64, max_steps: usize, init_delta: f64) -> Option<SlpResult> {
    let mut ctx = HighsCtx::new();
    slp_compact_with_ctx(&mut ctx, start, clearance, max_steps, init_delta, 1e-11)
}

pub fn slp_quick_compact(start: &Packing, clearance: f64) -> Option<SlpResult> {
    let mut ctx = HighsCtx::new();
    ctx.set_time_limit(6.0);
    slp_compact_with_ctx(&mut ctx, start, clearance, 14, 0.015, 1e-8)
}

/// Rectangular Contact-LP stretcher: minimizes width W subject to fixed height <= h_fixed
/// and strict non-overlap with `clearance`. Used by Fault-Line DP to stretch/compress gadgets.
pub fn slp_rect_compact_with_ctx(
    ctx: &mut HighsCtx,
    start: &Packing,
    h_fixed: f64,
    clearance: f64,
    max_steps: usize,
    init_delta: f64,
    min_delta: f64,
) -> Option<(Packing, f64, f64)> {
    let mut p = start.clone();
    center_packing_rect(&mut p);
    let (mut cur_w, mut cur_h) = measure_wh(&p);
    if cur_h > h_fixed && cur_h > 1e-6 {
        let sy = h_fixed / cur_h;
        for s in &mut p.squares {
            s.y *= sy;
        }
        center_packing_rect(&mut p);
        let wh = measure_wh(&p);
        cur_w = wh.0;
        cur_h = wh.1;
    }
    let mut cur_ov = max_overlap(&p.squares, clearance);
    let mut cur_hv = (cur_h - h_fixed).max(0.0);

    // Phase 1: Overlap & y-wall repair
    if cur_ov > 0.0 || cur_hv > 1e-10 {
        let mut r_delta = (4.0 * cur_ov.max(cur_hv)).clamp(1e-4, 0.04);
        for _ in 0..10 {
            if cur_ov <= 0.0 && cur_hv <= 1e-10 {
                break;
            }
            if r_delta < 1e-9 {
                break;
            }
            let d_th = (r_delta * 1.5).min(0.15);
            let Some((step, _, _, _, _)) =
                solve_one_lp_box(ctx, &p, cur_w, h_fixed, true, clearance, r_delta, d_th, 1.0, true)
            else {
                r_delta *= 0.35;
                continue;
            };
            let mut accepted = false;
            let cur_err = cur_ov + cur_hv;
            for &alpha in &[1.0, 0.6, 0.3] {
                let mut cand = apply_step(&p, &step, alpha);
                center_packing_rect(&mut cand);
                let (cw, ch) = measure_wh(&cand);
                let cov = max_overlap(&cand.squares, clearance);
                let chv = (ch - h_fixed).max(0.0);
                if (cov <= 0.0 && chv <= 1e-10) || cov + chv < cur_err * 0.85 {
                    p = cand;
                    cur_w = cw;
                    cur_h = ch;
                    cur_ov = cov;
                    cur_hv = chv;
                    accepted = true;
                    break;
                }
            }
            if !accepted {
                r_delta *= 0.35;
            }
        }
    }

    // Phase 2: Minimize W strictly subject to H <= h_fixed and non-overlap
    let mut delta = init_delta;
    let mut in_repair = cur_ov > 0.0 || cur_hv > 1e-10;
    for _ in 0..max_steps {
        if delta < min_delta && !in_repair {
            break;
        }
        let d_th = (delta * 1.5).min(0.12);
        let sp = if in_repair { 1e3 } else { 1e5 };
        let Some((step, pred_dw, _, _, _)) =
            solve_one_lp_box(ctx, &p, cur_w, h_fixed, true, clearance, delta, d_th, sp, in_repair)
        else {
            delta *= 0.25;
            if delta < min_delta {
                break;
            }
            continue;
        };

        let mut accepted = false;
        let mut try_cand = apply_step(&p, &step, 1.0);
        center_packing_rect(&mut try_cand);
        let (mut cw0, mut ch0) = measure_wh(&try_cand);
        let mut cov0 = max_overlap(&try_cand.squares, clearance);
        let mut chv0 = (ch0 - h_fixed).max(0.0);

        // Second-Order Correction (SOC) when curvature overshoot causes small overlap/wall violation
        if !in_repair && (cov0 > 0.0 || chv0 > 1e-10) && cov0.max(chv0) <= 5e-3 {
            let mut soc_p = try_cand.clone();
            let mut soc_w = cw0;
            let mut soc_ov = cov0;
            let mut soc_hv = chv0;
            for _ in 0..2 {
                let err = soc_ov.max(soc_hv);
                let d_soc = delta.min((4.0 * err.sqrt()).max(1e-8));
                let Some((sstep, _, _, _, _)) = solve_one_lp_box(
                    ctx,
                    &soc_p,
                    soc_w.max(cur_w - delta * 2.0),
                    h_fixed,
                    true,
                    clearance,
                    d_soc,
                    (d_soc * 1.5).min(0.08),
                    1.0,
                    true,
                ) else {
                    break;
                };
                let mut nxt = apply_step(&soc_p, &sstep, 1.0);
                center_packing_rect(&mut nxt);
                let (nw, nh) = measure_wh(&nxt);
                let nov = max_overlap(&nxt.squares, clearance);
                let nhv = (nh - h_fixed).max(0.0);
                if nov + nhv < (soc_ov + soc_hv) * 0.5 || (nov <= 0.0 && nhv <= 1e-10) {
                    soc_p = nxt;
                    soc_w = nw;
                    soc_ov = nov;
                    soc_hv = nhv;
                    if soc_ov <= 0.0 && soc_hv <= 1e-10 {
                        break;
                    }
                } else {
                    break;
                }
            }
            if soc_ov <= 0.0 && soc_hv <= 1e-10 && soc_w < cur_w - 1e-12 {
                let red = cur_w - soc_w;
                p = soc_p;
                cur_w = soc_w;
                cur_ov = soc_ov;
                cur_hv = soc_hv;
                accepted = true;
                if pred_dw < -1e-12 && red / (-pred_dw) > 0.7 {
                    delta = (delta * 1.5).min(0.05);
                }
            }
        }

        if !accepted {
            for &alpha in &[1.0, 0.7, 0.4, 0.2] {
                let (cand, cw, ch, cov, chv) = if alpha == 1.0 {
                    (try_cand.clone(), cw0, ch0, cov0, chv0)
                } else {
                    let mut c = apply_step(&p, &step, alpha);
                    center_packing_rect(&mut c);
                    let (cw1, ch1) = measure_wh(&c);
                    let cov1 = max_overlap(&c.squares, clearance);
                    let chv1 = (ch1 - h_fixed).max(0.0);
                    (c, cw1, ch1, cov1, chv1)
                };
                let ok = if in_repair {
                    (cov <= 0.0 && chv <= 1e-10) || (cov + chv < (cur_ov + cur_hv) * 0.75)
                } else {
                    cov <= 0.0 && ch <= h_fixed + 1e-10 && cw < cur_w - 1e-12
                };
                if ok {
                    let red = cur_w - cw;
                    p = cand;
                    cur_w = cw;
                    cur_ov = cov;
                    cur_hv = chv;
                    accepted = true;
                    if in_repair && cur_ov <= 0.0 && cur_hv <= 1e-10 {
                        in_repair = false;
                    } else if !in_repair && alpha == 1.0 && pred_dw < -1e-12 && red / (-pred_dw) > 0.7 {
                        delta = (delta * 1.5).min(0.05);
                    } else if alpha < 1.0 {
                        delta *= 0.5;
                    }
                    break;
                }
            }
        }
        if !accepted {
            delta *= 0.35;
            if !in_repair && pred_dw.abs() < 1e-11 {
                break;
            }
        }
        let _ = (cw0, ch0, cov0, chv0);
    }

    // Final exact feasibility check (dilate X only if tiny overlap remains, never violating h_fixed)
    center_packing_rect(&mut p);
    let (mut fw, mut fh) = measure_wh(&p);
    if fh > h_fixed + 1e-9 {
        return None;
    }
    let mut ov = max_overlap(&p.squares, 0.0);
    if ov > 0.0 {
        // Gentle X-only dilation up to +1e-4 to clear float round-off
        for &sx in &[1.0 + 1e-11, 1.0 + 1e-9, 1.0 + 1e-7, 1.0 + 1e-5, 1.0 + 1e-4] {
            let mut trial = p.clone();
            for s in &mut trial.squares {
                s.x *= sx;
            }
            if max_overlap(&trial.squares, 0.0) <= 0.0 {
                p = trial;
                center_packing_rect(&mut p);
                let wh = measure_wh(&p);
                fw = wh.0;
                fh = wh.1;
                ov = 0.0;
                break;
            }
        }
    }
    if ov > 0.0 || fh > h_fixed + 1e-9 {
        return None;
    }
    Some((p, fw, fh))
}

/// Minimal center-dilation repair matching avazaku407's `clear_contacts`.
fn clear_contacts_fast(p: &Packing, clearance: f64) -> Option<(Packing, f64)> {
    let mut ov = max_overlap(&p.squares, clearance);
    if ov > 0.05 {
        return None;
    }
    let mut q = p.clone();
    center_packing(&mut q);
    if ov > 0.0 {
        for _ in 0..3 {
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for s in &q.squares {
                min_x = min_x.min(s.x);
                max_x = max_x.max(s.x);
                min_y = min_y.min(s.y);
                max_y = max_y.max(s.y);
            }
            let cx = 0.5 * (min_x + max_x);
            let cy = 0.5 * (min_y + max_y);
            let sc = 1.0 + (ov + 1e-13) / (1.0 - ov).max(0.5);
            for s in &mut q.squares {
                s.x = cx + (s.x - cx) * sc;
                s.y = cy + (s.y - cy) * sc;
            }
            ov = max_overlap(&q.squares, clearance);
            if ov <= 0.0 {
                break;
            }
        }
        if ov > 0.0 {
            return None;
        }
    }
    center_packing(&mut q);
    let l = measure_side(&q);
    Some((q, l))
}

/// Long-horizon unscaled-trajectory Contact-LP creep (avazaku407):
/// advances unscaled coordinates by `alpha * step` for `n_steps` moves at fixed `radius`,
/// periodically checkpoints the tightest minimally-repaired box, then applies 6 progressively
/// smaller closing full steps from BOTH the final unscaled state and the best checkpoint.
pub fn slp_creep_with_ctx(
    ctx: &mut HighsCtx,
    start: &Packing,
    clearance: f64,
    n_steps: usize,
    radius: f64,
    alpha: f64,
) -> Option<SlpResult> {
    let mut p = start.clone();
    center_packing(&mut p);
    let mut best_p = p.clone();
    let mut best_l = measure_side(&p);
    if max_overlap(&best_p.squares, clearance) > 0.0 {
        if let Some((rep, rl)) = clear_contacts_fast(&best_p, clearance) {
            best_p = rep;
            best_l = rl;
        } else {
            best_l = f64::INFINITY;
        }
    }

    let mut cur_r = radius;
    for step_i in 0..n_steps {
        let cur_l = measure_side(&p);
        let cur_ov = max_overlap(&p.squares, clearance);
        let in_rep = cur_ov > 2e-3;
        let step_opt = solve_one_lp(ctx, &p, cur_l, clearance, cur_r, cur_r, 1e5, in_rep)
            .or_else(|| {
                cur_r *= 0.5;
                if cur_r < 1e-6 {
                    None
                } else {
                    solve_one_lp(ctx, &p, cur_l, clearance, cur_r, cur_r, 1e5, in_rep)
                }
            });
        let Some((step, _, _, _, _)) = step_opt else {
            break;
        };
        p = apply_step(&p, &step, alpha);
        center_packing(&mut p);

        if (step_i + 1) % 4 == 0 || step_i + 1 == n_steps {
            if let Some((rep, rl)) = clear_contacts_fast(&p, clearance) {
                if rl < best_l - 1e-13 {
                    best_l = rl;
                    best_p = rep;
                }
            }
        }
    }

    // 6 progressively smaller closing full steps on BOTH final unscaled state and best checkpoint
    let closing_radii: [f64; 6] = [2e-3, 5e-4, 1e-4, 2e-5, 4e-6, 1e-6];
    let starts = [p, best_p.clone()];
    for mut s_cur in starts {
        for &r_c in &closing_radii {
            let cl = measure_side(&s_cur);
            let Some((step, _, _, _, _)) =
                solve_one_lp(ctx, &s_cur, cl, clearance, r_c, r_c, 1e5, false)
            else {
                continue;
            };
            s_cur = apply_step(&s_cur, &step, 1.0);
            center_packing(&mut s_cur);
            if let Some((rep, rl)) = clear_contacts_fast(&s_cur, clearance) {
                if rl < best_l - 1e-13 {
                    best_l = rl;
                    best_p = rep;
                }
            }
        }
    }

    if !best_l.is_finite() {
        return None;
    }
    if let Some(pol) = slp_compact_with_ctx(ctx, &best_p, clearance, 32, 0.005, 1e-12) {
        if pol.l_side < best_l - 1e-13 {
            best_p = pol.packing;
        }
    }
    center_packing(&mut best_p);
    let final_l = certify_dd_and_dilate(&mut best_p, clearance.max(1.5e-13)).ok()?;
    Some(SlpResult {
        packing: best_p,
        l_side: final_l,
        forces: Vec::new(),
        fx: 0.5,
        fy: 0.5,
        steps: n_steps,
    })
}

pub fn slp_polish(start: &Packing, clearance: f64) -> Option<SlpResult> {
    let mut ctx = HighsCtx::new();
    ctx.set_time_limit(10.0);
    slp_compact_with_ctx(&mut ctx, start, clearance, 28, 1e-3, 1e-12)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::construct::diamond_5_packing;
    use crate::dd_sat::min_gap_dd;

    #[test]
    fn test_slp_compacts_n5_to_exact_opt() {
        let mut p = diamond_5_packing();
        // Loosen slightly
        for s in &mut p.squares {
            s.x *= 1.03;
            s.y *= 1.03;
        }
        p.squares[4].angle += 0.05;
        let l_start = measure_side(&p);
        let res = slp_compact(&p, 1.5e-13, 25, 0.05).expect("SLP failed on n=5");
        let opt = 2.0 + std::f64::consts::FRAC_1_SQRT_2;
        assert!(res.l_side < l_start - 0.05);
        assert!(
            (res.l_side - opt).abs() < 1e-9,
            "expected {}, got {} (err={})",
            opt,
            res.l_side,
            res.l_side - opt
        );
        let g = min_gap_dd(&res.packing.squares);
        assert!(g >= 1.4e-13, "dd min gap too small: {}", g);
        assert!((res.fx + res.fy - 1.0).abs() < 1e-6, "fx+fy={} ", res.fx + res.fy);
    }

    #[test]
    fn test_slp_creep_n5() {
        let mut p = diamond_5_packing();
        for s in &mut p.squares {
            s.x *= 1.002;
            s.y *= 1.002;
        }
        p.squares[4].angle += 0.005;
        let l_start = measure_side(&p);
        let mut ctx = HighsCtx::new();
        ctx.set_time_limit(5.0);
        let res = slp_creep_with_ctx(&mut ctx, &p, 1.5e-13, 64, 0.002, 0.5)
            .expect("slp_creep failed on n=5");
        let opt = 2.0 + std::f64::consts::FRAC_1_SQRT_2;
        assert!(res.l_side < l_start - 0.003, "l_side={} l_start={}", res.l_side, l_start);
        assert!(
            (res.l_side - opt).abs() < 1e-7,
            "expected {}, got {} (err={})",
            opt,
            res.l_side,
            res.l_side - opt
        );
        let g = min_gap_dd(&res.packing.squares);
        assert!(g >= 1.4e-13, "dd min gap too small: {}", g);
    }

    #[test]
    fn test_slp_rect_stretch() {
        let p = diamond_5_packing();
        let mut ctx = HighsCtx::new();
        ctx.set_time_limit(5.0);
        let (sp, w_final, h_final) =
            slp_rect_compact_with_ctx(&mut ctx, &p, 2.85, 1e-11, 20, 0.05, 1e-8)
                .expect("rect stretch failed on n=5");
        assert!(h_final <= 2.85 + 1e-9, "h_final={} exceeded 2.85", h_final);
        assert!(w_final < 2.70, "expected w_final < 2.70, got {}", w_final);
        assert!(max_overlap(&sp.squares, 0.0) <= 0.0, "overlap after stretch!");
    }
}
