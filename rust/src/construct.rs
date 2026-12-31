use crate::model::{Packing, Square};
use std::f64::consts::FRAC_PI_4;

/// Standard upright ceil(sqrt(n)) x ceil(sqrt(n)) grid packing.
pub fn grid_packing(n: usize) -> Packing {
    let k = (n as f64).sqrt().ceil() as usize;
    let mut squares = Vec::with_capacity(n);
    for i in 0..n {
        let r = i / k;
        let c = i % k;
        squares.push(Square {
            x: c as f64 + 0.5,
            y: r as f64 + 0.5,
            angle: 0.0,
        });
    }
    Packing { n, squares }
}

/// Exact known optimal 5-square diamond-in-corners packing: L = 2 + sqrt(2)/2.
pub fn diamond_5_packing() -> Packing {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let l = 2.0 + s + 1e-10;
    let c = 0.5 * l;
    Packing {
        n: 5,
        squares: vec![
            Square { x: 0.5, y: 0.5, angle: 0.0 },
            Square { x: l - 0.5, y: 0.5, angle: 0.0 },
            Square { x: 0.5, y: l - 0.5, angle: 0.0 },
            Square { x: l - 0.5, y: l - 0.5, angle: 0.0 },
            Square { x: c, y: c, angle: FRAC_PI_4 },
        ],
    }
}

/// Tilted-grid seed: place n squares on a rotated lattice inside a square container,
/// useful as an alternative basin initializer for small/medium n.
pub fn tilted_seed(n: usize, angle: f64, spacing: f64) -> Packing {
    let (sa, ca) = angle.sin_cos();
    let k = (n as f64).sqrt().ceil() as usize + 2;
    let half = 0.5 * k as f64 * spacing;
    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    for iy in 0..k {
        for ix in 0..k {
            let ux = (ix as f64 + 0.5) * spacing - half;
            let uy = (iy as f64 + 0.5) * spacing - half;
            let x = ux * ca - uy * sa;
            let y = ux * sa + uy * ca;
            let d = x.abs().max(y.abs());
            pts.push((d, x, y));
        }
    }
    pts.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let squares = pts
        .into_iter()
        .take(n)
        .map(|(_, x, y)| Square { x, y, angle })
        .collect();
    let mut p = Packing { n, squares };
    p.canonicalize();
    p
}
