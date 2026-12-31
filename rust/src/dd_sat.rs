use crate::geom::{measure_side, SpatialGrid};
use crate::model::{normalize_angle, Packing, Square};

/// Double-Double floating point number (hi + lo, ~31 decimal digits of precision).
#[derive(Clone, Copy, Debug)]
pub struct Dd(pub f64, pub f64);

#[inline]
fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let v = s - a;
    let e = (a - (s - v)) + (b - v);
    Dd(s, e)
}

#[inline]
fn quick_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let e = b - (s - a);
    Dd(s, e)
}

#[inline]
fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    // Hardware FMA when available, otherwise exact via f64::mul_add
    let e = a.mul_add(b, -p);
    Dd(p, e)
}

impl Dd {
    #[inline]
    pub fn from_f64(a: f64) -> Self {
        Dd(a, 0.0)
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        self.0 + self.1
    }

    #[inline]
    pub fn add(self, b: Self) -> Self {
        let s = two_sum(self.0, b.0);
        let t = two_sum(self.1, b.1);
        let c = quick_two_sum(s.0, s.1 + t.0);
        quick_two_sum(c.0, c.1 + t.1)
    }

    #[inline]
    pub fn sub(self, b: Self) -> Self {
        self.add(Dd(-b.0, -b.1))
    }

    #[inline]
    pub fn neg(self) -> Self {
        Dd(-self.0, -self.1)
    }

    #[inline]
    pub fn abs(self) -> Self {
        if self.0 < 0.0 || (self.0 == 0.0 && self.1 < 0.0) {
            self.neg()
        } else {
            self
        }
    }

    #[inline]
    pub fn mul(self, b: Self) -> Self {
        let p = two_prod(self.0, b.0);
        let lo = p.1 + self.0 * b.1 + self.1 * b.0;
        quick_two_sum(p.0, lo)
    }

    #[inline]
    pub fn mul_f64(self, b: f64) -> Self {
        let p = two_prod(self.0, b);
        quick_two_sum(p.0, p.1 + self.1 * b)
    }

    #[inline]
    pub fn div(self, b: Self) -> Self {
        let q1 = self.0 / b.0;
        let r = self.sub(b.mul_f64(q1));
        let q2 = r.0 / b.0;
        let r2 = r.sub(b.mul_f64(q2));
        let q3 = r2.0 / b.0;
        let out = quick_two_sum(q1, q2);
        out.add(Dd::from_f64(q3))
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        if self.0 <= 0.0 {
            return Dd(0.0, 0.0);
        }
        let x0 = self.0.sqrt();
        // One Newton step doubles precision from 53 -> 106 bits
        let x = Dd::from_f64(x0);
        let x2 = x.mul(x);
        let diff = self.sub(x2);
        let corr = diff.div(x.mul_f64(2.0));
        x.add(corr)
    }
}

/// High-precision sin/cos in Double-Double for |theta| <= pi/2 using range reduction + Taylor.
/// Accurate to < 1e-29 (far beyond the ~1e-13 certification threshold).
pub fn sin_cos_dd(theta: f64) -> (Dd, Dd) {
    // Shift by exact pi/4 multiples isn't needed if |theta| <= 0.8; divide by 2^k so |t| < 1/128
    let mut t = Dd::from_f64(theta);
    let k = 8usize;
    let scale = 1.0 / ((1u32 << k) as f64);
    t = t.mul_f64(scale);

    // sin(t) = t - t^3/6 + t^5/120 - t^7/5040 + t^9/362880 - t^11/39916800
    // cos(t) = 1 - t^2/2 + t^4/24 - t^6/720 + t^8/40320 - t^10/3628800
    let t2 = t.mul(t);
    let mut s = Dd::from_f64(1.0 / 39916800.0).neg();
    s = s.mul(t2).add(Dd::from_f64(1.0 / 362880.0));
    s = s.mul(t2).add(Dd::from_f64(-1.0 / 5040.0));
    s = s.mul(t2).add(Dd::from_f64(1.0 / 120.0));
    s = s.mul(t2).add(Dd::from_f64(-1.0 / 6.0));
    s = s.mul(t2).add(Dd::from_f64(1.0));
    s = s.mul(t);

    let mut c = Dd::from_f64(-1.0 / 3628800.0);
    c = c.mul(t2).add(Dd::from_f64(1.0 / 40320.0));
    c = c.mul(t2).add(Dd::from_f64(-1.0 / 720.0));
    c = c.mul(t2).add(Dd::from_f64(1.0 / 24.0));
    c = c.mul(t2).add(Dd::from_f64(-0.5));
    c = c.mul(t2).add(Dd::from_f64(1.0));

    // Double angle k times
    for _ in 0..k {
        let s_new = s.mul(c).mul_f64(2.0);
        let c_new = c.mul(c).sub(s.mul(s));
        s = s_new;
        c = c_new;
    }
    (s, c)
}

/// Exact Double-Double SAT gap between two unit squares (side = 1.0).
/// Positive => separated, negative => overlapping.
pub fn sat_gap_dd(a: Square, b: Square) -> f64 {
    let dx = Dd::from_f64(b.x).sub(Dd::from_f64(a.x));
    let dy = Dd::from_f64(b.y).sub(Dd::from_f64(a.y));
    let (sa, ca) = sin_cos_dd(a.angle);
    let (sb, cb) = sin_cos_dd(b.angle);

    // cos(b - a) = cb*ca + sb*sa, sin(b - a) = sb*ca - cb*sa
    let cdt = cb.mul(ca).add(sb.mul(sa)).abs();
    let sdt = sb.mul(ca).sub(cb.mul(sa)).abs();
    let limit = Dd::from_f64(0.5).mul(Dd::from_f64(1.0).add(cdt).add(sdt));

    let p0 = dx.mul(ca).add(dy.mul(sa)).abs();
    let p1 = dx.neg().mul(sa).add(dy.mul(ca)).abs();
    let p2 = dx.mul(cb).add(dy.mul(sb)).abs();
    let p3 = dx.neg().mul(sb).add(dy.mul(cb)).abs();

    let g0 = p0.sub(limit).to_f64();
    let g1 = p1.sub(limit).to_f64();
    let g2 = p2.sub(limit).to_f64();
    let g3 = p3.sub(limit).to_f64();
    g0.max(g1).max(g2.max(g3))
}

/// Minimum exact Double-Double separation gap over all near pairs of unit squares (side = 1.0).
/// Returns +inf if n <= 1 or no near pairs exist.
pub fn min_gap_dd(squares: &[Square]) -> f64 {
    let n = squares.len();
    if n <= 1 {
        return f64::INFINITY;
    }
    let mut flat = Vec::with_capacity(3 * n);
    for s in squares {
        flat.push(s.x);
        flat.push(s.y);
        flat.push(s.angle);
    }
    let mut grid = SpatialGrid::new(1.55);
    grid.build(&flat, n);
    let mut min_g = f64::INFINITY;
    grid.for_each_pair(&flat, n, |i, j| {
        let a = squares[i];
        let b = squares[j];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        if dx * dx + dy * dy > 2.25 {
            return;
        }
        // Only run dd SAT when pair could plausibly be near contact
        let ov_f64 = crate::geom::sat_overlap_exact(a, b, 1.0);
        if ov_f64 > -1e-5 {
            let g = sat_gap_dd(a, b);
            if g < min_g {
                min_g = g;
            }
        }
    });
    min_g
}

/// Center packing around origin [-L/2, +L/2]^2 and normalize angles into (-pi/4, pi/4].
/// Call BEFORE final SLP polish / dd certification, NEVER after!
pub fn center_packing(p: &mut Packing) {
    if p.squares.is_empty() {
        return;
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for s in &mut p.squares {
        s.angle = normalize_angle(s.angle);
        let r = 0.5 * (s.angle.cos().abs() + s.angle.sin().abs());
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

/// Double-double certify a packing with closed-form center dilation safety net
/// AND verify lossless float64 round-trip. Does NOT call canonicalize() afterwards!
pub fn certify_dd_and_dilate(p: &mut Packing, target_clearance: f64) -> Result<f64, String> {
    if p.n <= 1 {
        return Ok(1.0);
    }
    let mut g_min = min_gap_dd(&p.squares);
    if g_min < target_clearance {
        // Apply closed-form dilation around centroid
        let mut mx = 0.0;
        let mut my = 0.0;
        for s in &p.squares {
            mx += s.x;
            my += s.y;
        }
        mx /= p.n as f64;
        my /= p.n as f64;
        for attempt in 0..3 {
            let mult = if attempt == 0 { 2.2 } else { 4.0 };
            let eta = mult * (target_clearance * 1.25 - g_min);
            if eta <= 0.0 || !eta.is_finite() || eta > 1e-3 {
                return Err(format!("dd dilation infeasible: g_min={:.3e} eta={:.3e}", g_min, eta));
            }
            for s in &mut p.squares {
                s.x = mx + (s.x - mx) * (1.0 + eta);
                s.y = my + (s.y - my) * (1.0 + eta);
            }
            g_min = min_gap_dd(&p.squares);
            if g_min >= target_clearance {
                break;
            }
        }
    }
    if g_min < target_clearance * 0.5 {
        return Err(format!("dd certification failed: g_min={:.3e}", g_min));
    }
    // Verify lossless string round-trip
    let rt: Vec<Square> = p
        .squares
        .iter()
        .map(|s| Square {
            x: format!("{}", s.x).parse().unwrap_or(s.x),
            y: format!("{}", s.y).parse().unwrap_or(s.y),
            angle: format!("{}", if s.angle == 0.0 { 0.0 } else { s.angle })
                .parse()
                .unwrap_or(s.angle),
        })
        .collect();
    let g_rt = min_gap_dd(&rt);
    if g_rt <= 0.0 {
        return Err(format!("float64 round-trip failed dd SAT: g_rt={:.3e}", g_rt));
    }
    Ok(measure_side(p))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_4;

    #[test]
    fn test_sin_cos_dd_accuracy() {
        let a = FRAC_PI_4;
        let (s, c) = sin_cos_dd(a);
        let diff = (s.sub(c)).abs().to_f64();
        assert!(diff < 1e-15, "sin(pi/4)-cos(pi/4) = {}", diff);
        let norm = s.mul(s).add(c.mul(c)).sub(Dd::from_f64(1.0)).abs().to_f64();
        assert!(norm < 1e-24, "sin^2+cos^2-1 = {}", norm);
    }

    #[test]
    fn test_dd_sat_exact_touch_and_gap() {
        let a = Square { x: 0.3, y: 0.5, angle: 0.0 };
        let b = Square { x: 1.3, y: 0.5, angle: 0.0 };
        // In IEEE-754 f64, 1.3 - 0.3 = 1.0 + 5.55e-17 (captured accurately by dd SAT!)
        let g = sat_gap_dd(a, b);
        assert!((g - 5.551115123125783e-17).abs() < 1e-28, "g={}", g);

        let a2 = Square { x: 0.1, y: 0.5, angle: 0.0 };
        let b2 = Square { x: 1.1, y: 0.5, angle: 0.0 };
        // In IEEE-754 f64, 1.1 = 1.1000000000000000888, 0.1 = 0.10000000000000000555
        let g_neg = sat_gap_dd(a2, b2);
        assert!(g_neg.abs() < 1e-15, "g_neg={}", g_neg);

        let c = Square { x: 0.5, y: 0.5, angle: 0.0 };
        let d = Square { x: 1.5 + 1e-13, y: 0.5, angle: 0.0 };
        let g2 = sat_gap_dd(c, d);
        assert!((g2 - 1e-13).abs() < 1e-16, "g2={}", g2);
    }
}
